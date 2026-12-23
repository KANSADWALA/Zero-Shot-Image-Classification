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

# -------------------
# MODELS
# -------------------
# Every model in this list is evaluated in turn by main.py; each gets its own
# sub-folder inside RESULTS_DIR. All of them load through Hugging Face
# transformers (CLIPModel). Comment entries out to shorten a run.
MODEL_NAMES = [
    "openai/clip-vit-base-patch32",              # ViT-B/32, OpenAI (original study)
    "openai/clip-vit-base-patch16",              # ViT-B/16, OpenAI
    "openai/clip-vit-large-patch14",             # ViT-L/14, OpenAI
    "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",     # ViT-B/32, OpenCLIP weights trained on LAION-2B
]
MODEL_NAME = MODEL_NAMES[0]   # default for scripts that use a single model


def model_slug(model_name):
    """Folder-safe short name for a model id, e.g. 'openai_clip-vit-base-patch32'."""
    return model_name.replace("/", "_").replace("\\", "_")

# Performance optimization settings
BATCH_SIZE = 64          # Larger batches → fewer GPU kernel launches, better throughput
MAX_WORKERS = min(4, mp.cpu_count())   # 4 workers is enough for I/O
PREFETCH_FACTOR = 2      # With only 4 workers this is safe (4*2=8 batches prefetched)
# Threads used to resize/normalise images before they go to the GPU. The image
# processor is the bottleneck for 32x32 inputs; results are identical to 1 thread.
PREPROCESS_THREADS = min(4, mp.cpu_count())

# Set True to recompute a model/suite even if its results already exist.
# With False, an interrupted run continues where it stopped.
FORCE_RERUN = False

# Image embeddings of the clean splits and CIFAR-100-C (about 1 GB per model) are kept
# here, so adding prompts or changing the probe does not need the GPU hours again.
# Delete a model's folder if the dataset or the preprocessing changes.
EMBEDDING_CACHE = os.path.join("data", "embeddings")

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

# Prompt ensembles: the class text embedding is the (re-normalised) mean of the
# embeddings of every template in the list. They are reported next to the
# single templates under the names given here.
CLIP_IMAGENET_TEMPLATES = [
    "a bad photo of a {}.", "a photo of many {}.", "a sculpture of a {}.",
    "a photo of the hard to see {}.", "a low resolution photo of the {}.",
    "a rendering of a {}.", "graffiti of a {}.", "a bad photo of the {}.",
    "a cropped photo of the {}.", "a tattoo of a {}.", "the embroidered {}.",
    "a photo of a hard to see {}.", "a bright photo of a {}.",
    "a photo of a clean {}.", "a photo of a dirty {}.", "a dark photo of the {}.",
    "a drawing of a {}.", "a photo of my {}.", "the plastic {}.",
    "a photo of the cool {}.", "a close-up photo of a {}.",
    "a black and white photo of the {}.", "a painting of the {}.",
    "a painting of a {}.", "a pixelated photo of the {}.", "a sculpture of the {}.",
    "a bright photo of the {}.", "a cropped photo of a {}.", "a plastic {}.",
    "a photo of the dirty {}.", "a jpeg corrupted photo of a {}.",
    "a blurry photo of the {}.", "a photo of the {}.", "a good photo of the {}.",
    "a rendering of the {}.", "a {} in a video game.", "a photo of one {}.",
    "a doodle of a {}.", "a close-up photo of the {}.", "a photo of a {}.",
    "the origami {}.", "the {} in a video game.", "a sketch of a {}.",
    "a doodle of the {}.", "a origami {}.", "a low resolution photo of a {}.",
    "the toy {}.", "a rendition of the {}.", "a photo of the clean {}.",
    "a photo of a large {}.", "a rendition of a {}.", "a photo of a nice {}.",
    "a photo of a weird {}.", "a blurry photo of a {}.", "a cartoon {}.",
    "art of a {}.", "a sketch of the {}.", "a embroidered {}.",
    "a pixelated photo of a {}.", "itap of the {}.",
    "a jpeg corrupted photo of the {}.", "a good photo of a {}.", "a plushie {}.",
    "a photo of the nice {}.", "a photo of the small {}.", "a photo of the weird {}.",
    "the cartoon {}.", "art of the {}.", "a drawing of the {}.",
    "a photo of the large {}.", "a black and white photo of a {}.",
    "the plushie {}.", "a dark photo of a {}.", "itap of a {}.",
    "graffiti of the {}.", "a toy {}.", "itap of my {}.", "a photo of a cool {}.",
    "a photo of a small {}.", "a tattoo of the {}.",
]
assert len(CLIP_IMAGENET_TEMPLATES) == 80

ENSEMBLE_PREFIX = "ensemble: "
PROMPT_ENSEMBLES = {
    ENSEMBLE_PREFIX + "13 study templates": PROMPT_TEMPLATES,
    ENSEMBLE_PREFIX + "80 CLIP templates":  CLIP_IMAGENET_TEMPLATES,
}

# -------------------
# REPRODUCIBILITY / EVALUATION SET
# -------------------
SEED = 42

# Split used for evaluation: "test" (the official CIFAR-100 test split,
# 100 images/class) or "val" (held out from training, 100 images/class).
# The linear probe is trained on the train split only, so both are unseen.
EVAL_SPLIT = "test"

# Images per class in the evaluation set. None uses the whole split (10,000
# images). An integer draws a seeded, class-balanced subset (e.g. 30 -> 3,000).
EVAL_SAMPLES_PER_CLASS = None

# Linear probe: C is chosen on the validation split. The features are L2-normalised,
# so a small C over-regularises badly (0.1 cost about 13 points of accuracy).
PROBE_C_GRID = (0.1, 1, 10, 100, 1000)

# Bootstrap resamples (over images) for the 95% confidence intervals.
N_BOOTSTRAP = 1000

# -------------------
# CIFAR-100-C (standard corruption benchmark, downloaded automatically)
# -------------------
RUN_CUSTOM_SUITE = True      # the albumentations suite defined below
RUN_CIFAR100C    = True      # CIFAR-100-C: 15 benchmark corruptions x 5 severities
CIFAR100C_INCLUDE_EXTRA = False   # True also runs the 4 extra corruptions (19 in total)
CIFAR100C_DIR = os.path.join("data", "CIFAR-100-C")
CIFAR100C_URLS = [           # tried in order
    "https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1",
    "https://zenodo.org/api/records/3555552/files/CIFAR-100-C.tar/content",
    "https://zenodo.org/record/3555552/files/CIFAR-100-C.tar",
]
CIFAR100C_MD5 = "11f0ed0f1191edbf9fa23466ae6021d3"


# Custom suite: one fixed parameter per severity 1-5, scaled for native 32x32
# images. Blur, noise, lighting and JPEG values follow the CIFAR-100-C scale
# (Hendrycks & Dietterich, 2019). There are no random ranges, so a higher severity
# is always a stronger corruption, and no level erases the image.
CORRUPTION_LEVELS = {
    "gaussian_blur":     [0.4, 0.6, 0.7, 0.8, 1.0],        # sigma, pixels
    "motion_blur":       [3, 5, 7, 9, 11],                 # kernel length, pixels
    "gaussian_noise":    [0.04, 0.06, 0.08, 0.09, 0.10],   # std, fraction of 255
    "salt_pepper_noise": [0.01, 0.02, 0.03, 0.05, 0.07],   # fraction of pixels
    "random_occlusion":  [2, 4, 6, 8, 10],                 # number of 4x4 holes
    "cutout":            [8, 10, 12, 14, 16],              # side of one square hole
    "brightness":        [0.05, 0.10, 0.15, 0.20, 0.30],   # added, fraction of 255
    "contrast":          [0.75, 0.50, 0.40, 0.30, 0.15],   # contrast kept around the mean
    "jpeg":              [80, 65, 58, 50, 40],             # JPEG quality
}

_BUILDERS = {
    "gaussian_blur":     lambda v: A.GaussianBlur(blur_limit=0, sigma_limit=(v, v), p=1.0),
    "motion_blur":       lambda v: A.MotionBlur(blur_limit=(v, v), allow_shifted=False, p=1.0),
    "gaussian_noise":    lambda v: A.GaussNoise(std_range=(v, v), p=1.0),
    "salt_pepper_noise": lambda v: A.SaltAndPepper(amount=(v, v), salt_vs_pepper=(0.5, 0.5), p=1.0),
    "random_occlusion":  lambda v: A.CoarseDropout(num_holes_range=(v, v), hole_height_range=(4, 4),
                                                   hole_width_range=(4, 4), p=1.0),
    "cutout":            lambda v: A.CoarseDropout(num_holes_range=(1, 1), hole_height_range=(v, v),
                                                   hole_width_range=(v, v), p=1.0),
    "brightness":        lambda v: A.RandomBrightnessContrast(brightness_limit=(v, v),
                                                              contrast_limit=(0, 0), p=1.0),
    "contrast":          lambda v: A.ColorJitter(brightness=(1, 1), contrast=(v, v),
                                                 saturation=(1, 1), hue=(0, 0), p=1.0),
    "jpeg":              lambda v: A.ImageCompression(quality_range=(v, v), p=1.0),
}

# Each entry maps a severity s (1..5) to an albumentations transform applied to the
# raw 32x32 image before CLIP preprocessing. Randomness is seeded per (corruption,
# severity) in data_loader.build_corruption(), so every prompt and the linear probe
# are evaluated on identical corrupted images.
CORRUPTIONS = {
    name: (lambda s, name=name: _BUILDERS[name](CORRUPTION_LEVELS[name][s - 1]))
    for name in CORRUPTION_LEVELS
}

# Five severity levels, as in ImageNet-C / CIFAR-100-C
SEVERITY_LEVELS = [1, 2, 3, 4, 5]
