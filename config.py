import os
import torch
import multiprocessing as mp
import albumentations as A

# -------------------
# CONFIG
# ------------------- 

# For CIFAR-100 dataset
DATASET_NAME = "cifar-100-python"  
OUTPUT_DIR = f"{DATASET_NAME}_processed"
TRAIN_DIR = os.path.join(OUTPUT_DIR, "train")
VAL_DIR = os.path.join(OUTPUT_DIR, "val") 
TEST_DIR = os.path.join(OUTPUT_DIR, "test")

# Create directories
for dir_path in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
    os.makedirs(dir_path, exist_ok=True)

RESULTS_DIR = "results_zero_shot_research"
os.makedirs(RESULTS_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "openai/clip-vit-base-patch32"

# Performance optimization settings
BATCH_SIZE = 64          # Larger batches → fewer GPU kernel launches, better throughput
MAX_WORKERS = min(4, mp.cpu_count())   # 12 workers * prefetch = RAM explosion; 4 is enough for I/O
CHUNK_SIZE = 100
PREFETCH_FACTOR = 2      # With only 4 workers this is safe (4*2=8 batches prefetched)

# Prompt templates from PDF requirements
PROMPT_TEMPLATES = [
    # Default
    "a photo of a {}",
    
    # Visual Context 
    "a blurry image of a {}",
    "a microscopic image of a {}",
    
    # Descriptive Adjective 
    "a high resolution image of a {}",
    "a low-light photo of a {}",
    "a close-up photo of a {}",
    "a cropped image of a {}",
    "a bright photo of a {}",
    "a black and white photo of a {}",

    # Appropriate to CIFAR100 Dataset
    "a realistic photo of a {}",
    "a wild {} in its natural habitat",
    "a {} photographed outdoors",
    
    # Additional variations
    "a painting of a {}",
]

# Corruption types from PDF
CORRUPTIONS = {
    # Blur
    "gaussian_blur": lambda s: A.GaussianBlur(blur_limit=(1 + s*2, 3 + s*2), p=1.0),
    "motion_blur": lambda s: A.MotionBlur(blur_limit=3 + s*2, p=1.0),
    
    # Noise
    "gaussian_noise": lambda s: A.GaussNoise(var_limit=(10*(s**2), 30*(s**2)), p=1.0),
    "salt_pepper_noise": lambda s: A.Compose([
        A.CoarseDropout(max_holes=s*20, max_height=1, max_width=1, fill_value=0, p=0.5),
        A.CoarseDropout(max_holes=s*20, max_height=1, max_width=1, fill_value=255, p=0.5),
    ]),
    
    # Occlusion - Fixed the cutout corruption
    "random_occlusion": lambda s: A.CoarseDropout(max_holes=1+s, max_height=16*s, max_width=16*s, p=1.0),
    "cutout": lambda s: A.CoarseDropout(max_holes=s, max_height=16*s, max_width=16*s, p=1.0, fill_value=0),
    
    # Lighting
    "brightness": lambda s: A.RandomBrightnessContrast(brightness_limit=0.1*s, contrast_limit=0.0, p=1.0),
    "contrast": lambda s: A.RandomBrightnessContrast(brightness_limit=0.0, contrast_limit=0.1*s, p=1.0),
    
    # Compression
    "jpeg": lambda s: A.ImageCompression(quality_lower=100 - 15*s, quality_upper=100 - 10*s, p=1.0),
}

SEVERITY_LEVELS = [1, 3, 5] #SEVERITY_LEVELS = [1, 2, 3, 4, 5]  # Using ImageNet-C levels as specified