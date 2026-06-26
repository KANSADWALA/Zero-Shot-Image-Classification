import os
import torch
import numpy as np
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

# Corruption types
CORRUPTIONS = {
    # Blur
    "gaussian_blur": lambda s: A.GaussianBlur(blur_limit=(3 + s*4, 5 + s*4), p=1.0),
    "motion_blur": lambda s: A.MotionBlur(blur_limit=(3 + s*2, 5 + s*2), p=1.0),

    # Noise
    "gaussian_noise": lambda s: A.GaussNoise(std_range=(s*0.04, s*0.08), p=1.0),
    "salt_pepper_noise": lambda s: A.CoarseDropout(num_holes_range=(s*10, s*20), hole_height_range=(1,1), hole_width_range=(1,1), p=1.0),

    # Occlusion
    "random_occlusion": lambda s: A.CoarseDropout(num_holes_range=(1, 1+s), hole_height_range=(max(1,4*s), max(2,8*s)), hole_width_range=(max(1,4*s), max(2,8*s)), p=1.0),
    "cutout": lambda s: A.CoarseDropout(num_holes_range=(s, s), hole_height_range=(4*s, 8*s), hole_width_range=(4*s, 8*s), p=1.0),

    # Lighting/Photometric
    "brightness": lambda s: A.RandomBrightnessContrast(brightness_limit=(s*0.1, s*0.2), contrast_limit=(0, 0), p=1.0),
    "contrast":   lambda s: A.RandomBrightnessContrast(brightness_limit=(0, 0), contrast_limit=(s*0.1, s*0.2), p=1.0),

    # Compression
    "jpeg": lambda s: A.ImageCompression(quality_range=(100 - 15*s, 100 - 10*s), p=1.0),
    }

#SEVERITY_LEVELS = [1, 2, 3, 4, 5]  # Original severity levels from ImageNet-C;
SEVERITY_LEVELS = [1, 3, 5] 
