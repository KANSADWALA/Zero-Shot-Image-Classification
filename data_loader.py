import os
import random
import zlib
import concurrent.futures
from collections import defaultdict
from PIL import Image
import numpy as np
import torch
import albumentations as A
from torch.utils.data import Dataset
from tqdm import tqdm
from config import MAX_WORKERS, SEED, CORRUPTIONS


def build_corruption(corruption_name, severity, seed=SEED):
    """
    Build a seeded corruption transform for one (corruption, severity) pair.

    The transform's random state is fixed by (seed, corruption_name, severity),
    so iterating a dataset in order (shuffle=False, num_workers=0) always yields
    exactly the same corrupted images. This is what lets every prompt template
    and the linear probe be compared on identical inputs.

    Returns:
        albumentations.Compose: call as ``fn(image=np_array)["image"]``
    """
    key = f"{corruption_name}:{severity}".encode()
    derived_seed = (int(seed) + zlib.crc32(key)) % (2**31 - 1)
    return A.Compose([CORRUPTIONS[corruption_name](severity)], seed=derived_seed)


def stratified_subset(image_list, n_per_class=None, seed=SEED):
    """
    Draw a class-balanced, reproducible subset of an image list.

    Args:
        image_list (list): dicts with 'path', 'class', 'class_idx'
        n_per_class (int | None): images to keep per class; None keeps everything
        seed (int): RNG seed

    Returns:
        list: subset ordered by (class_idx, path) so the order is deterministic
    """
    by_class = defaultdict(list)
    for item in image_list:
        by_class[item["class_idx"]].append(item)

    rng = random.Random(seed)
    subset = []
    for class_idx in sorted(by_class):
        items = sorted(by_class[class_idx], key=lambda d: d["path"])
        if n_per_class is not None and len(items) > n_per_class:
            items = sorted(rng.sample(items, n_per_class), key=lambda d: d["path"])
        subset.extend(items)
    return subset


def custom_collate_fn(batch):
    """
    Custom collate function to handle PIL Images in DataLoader batches.

    Converts a batch of items from the dataset into dictionaries while keeping
    images as a list of PIL Image objects instead of converting to tensors.

    Args:
        batch (list): List of items from the dataset, each containing 'image',
                     'class_idx', and 'class_name' keys.

    Returns:
        dict: Dictionary with keys:
            - 'image': List of PIL Image objects
            - 'class_idx': Tensor of shape (batch_size,) with class indices
            - 'class_name': List of class name strings
    """
    images = [item['image'] for item in batch]
    class_indices = torch.tensor([item['class_idx'] for item in batch])
    class_names = [item['class_name'] for item in batch]

    return {
        'image': images,  # Keep as list of PIL Images
        'class_idx': class_indices,
        'class_name': class_names
    }


class ImageDataset(Dataset):
    """
    Optimized PyTorch Dataset for loading and processing images with optional corruptions.
    
    Handles loading images from disk, applying augmentations/corruptions, and providing
    structured access to image data with corresponding labels. Includes error handling
    for failed image loads.
    
    Attributes:
        image_list (list): List of dicts with keys 'path', 'class', 'class_idx'
        corruption_fn (callable, optional): Function to apply image corruption
        transform (callable, optional): Albumentations or torchvision transforms
    """
    def __init__(self, image_list, corruption_fn=None, transform=None):
        """
        Initialize the ImageDataset.
        
        Args:
            image_list (list): List of image metadata dictionaries containing:
                - 'path' (str): File path to the image
                - 'class' (str): Class name
                - 'class_idx' (int): Numeric class index
            corruption_fn (callable, optional): Function to apply corruptions to images.
                Should accept image as numpy array and return dict with 'image' key.
            transform (callable, optional): Additional transforms to apply (torchvision/albumentations)
        """
        self.image_list = image_list
        self.corruption_fn = corruption_fn
        self.transform = transform
        
    def __len__(self):
        """
        Return the total number of images in the dataset.
        
        Returns:
            int: Number of images in image_list
        """
        return len(self.image_list)
    
    def __getitem__(self, idx):
        """
        Load and return a single image with its label.
        
        Loads image from disk, converts to RGB, applies optional corruption,
        and returns as dictionary. Includes fallback for failed loads.
        
        Args:
            idx (int): Index of the image to load
        
        Returns:
            dict: Contains keys:
                - 'image': PIL Image object (RGB)
                - 'class_idx': Integer class index
                - 'class_name': String class name
        """
        item = self.image_list[idx]
        
        # Load image
        try:
            img = Image.open(item["path"]).convert("RGB")
            img_np = np.array(img)
            
            # Apply corruption if specified
            if self.corruption_fn:
                img_np = self.corruption_fn(image=img_np)["image"]
            
            img = Image.fromarray(img_np)
            
            return {
                'image': img,
                'class_idx': item["class_idx"],
                'class_name': item["class"]
            }
        except Exception as e:
            print(f"Error loading image {item['path']}: {e}")
            # Return a dummy black image if loading fails
            dummy_img = Image.new('RGB', (224, 224), color='black')
            return {
                'image': dummy_img,
                'class_idx': item["class_idx"],
                'class_name': item["class"]
            }

class ArrayImageDataset(Dataset):
    """
    Dataset over images already held in memory as a uint8 array [N, H, W, 3]
    (used for CIFAR-100-C, which ships as .npy files).
    """
    def __init__(self, images, labels, classes=None):
        if len(images) != len(labels):
            raise ValueError(f"{len(images)} images but {len(labels)} labels")
        self.images = images
        self.labels = np.asarray(labels).astype(int)
        self.classes = classes

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        label = int(self.labels[idx])
        return {
            'image': Image.fromarray(np.asarray(self.images[idx])),
            'class_idx': label,
            'class_name': self.classes[label] if self.classes else str(label),
        }


def sort_by_file_index(image_list):
    """
    Order images by the integer in their file name.

    data_setup.py saves every image as ``<dataset index>.png``, so for the test
    split this reproduces the original CIFAR-100 test order, which is also the
    order used inside the CIFAR-100-C arrays.
    """
    def index_of(item):
        return int(os.path.splitext(os.path.basename(item["path"]))[0])
    return sorted(image_list, key=index_of)


def load_images_parallel(data_dir, max_workers=MAX_WORKERS):
    """
    Load dataset from disk structure using parallel processing.
    
    Scans a directory structure organized as data_dir/class_name/image_files
    and loads metadata for all images. Uses ThreadPoolExecutor for parallel
    I/O operations to speed up directory traversal.
    
    Args:
        data_dir (str): Root directory containing class subdirectories
        max_workers (int): Number of parallel threads for I/O operations
    
    Returns:
        tuple: (all_images, classes) where:
            - all_images (list): List of dicts with 'path', 'class', 'class_idx' keys
            - classes (list): Sorted list of unique class names
    
    Example:
        images, classes = load_images_parallel('data/train', max_workers=8)
    """
    def load_class_images(class_name):
        """
        Helper function to load all images from a single class directory.
        
        Args:
            class_name (str): Name of the class directory
        
        Returns:
            tuple: (class_name, image_filenames) where image_filenames is a list
        """
        class_dir = os.path.join(data_dir, class_name)
        images = []
        if os.path.isdir(class_dir):
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    images.append(img_name)
        return class_name, images
    
    classes = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    
    # Parallel loading of class information
    all_images = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_class = {executor.submit(load_class_images, class_name): class_name for class_name in classes}
        
        for future in tqdm(concurrent.futures.as_completed(future_to_class), total=len(classes), desc="Loading classes"):
            class_name, img_names = future.result()
            class_idx = classes.index(class_name)
            
            for img_name in img_names:
                all_images.append({
                    'path': os.path.join(data_dir, class_name, img_name),
                    'class': class_name,
                    'class_idx': class_idx
                })

    # Threads finish in arbitrary order; sort so the list is identical on every run
    all_images.sort(key=lambda d: (d['class_idx'], d['path']))

    return all_images, classes