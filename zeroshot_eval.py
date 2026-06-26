import numpy as np
import pandas as pd 
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader 
from config import MAX_WORKERS, PREFETCH_FACTOR, CORRUPTIONS, SEVERITY_LEVELS
from data_loader import ImageDataset, custom_collate_fn

# Function to perform zero-shot classification
def zero_shot_eval(clipwrap, dataset, classes, templates, topk=(1, 5)):
    """
    Perform zero-shot classification evaluation with multiple prompt templates.
    
    Evaluates CLIP's ability to classify images using text prompts without
    fine-tuning. Tests multiple templates and computes top-k accuracies.
    Uses batch processing for GPU efficiency.
    
    Args:
        clipwrap (CLIPWrapper): Initialized CLIP wrapper instance
        dataset (ImageDataset): Dataset containing images and labels
        classes (list): List of class names
        templates (list): List of prompt templates with {} placeholder for class name
        topk (tuple): Top-k accuracies to compute (default: (1, 5))
    
    Returns:
        pd.DataFrame: Results with columns 'prompt', 'top1', 'top5', 'total_samples'
    
    Example:
        templates = ['a photo of a {}', 'a picture of a {}']
        results_df = zero_shot_eval(clipwrap, dataset, classes, templates)
    """
    results = []
    
    # Create DataLoader for efficient batching
    dataloader = DataLoader(dataset, batch_size=clipwrap.batch_size,
                      shuffle=False, num_workers=MAX_WORKERS,
                      pin_memory=False, prefetch_factor=PREFETCH_FACTOR,
                      collate_fn=custom_collate_fn)
    
    for template in tqdm(templates, desc="Evaluating prompts"):
        # Create text embeddings for all classes (vectorized)
        text_list = [template.format(class_name) for class_name in classes]
        txt_emb = clipwrap.batch_text_embeddings(text_list)
        
        predictions = []
        true_labels = []
        
        # Process images in batches
        for batch in tqdm(dataloader, desc=f"Processing batches - {template[:30]}...", leave=False):
            images = batch['image']
            labels = batch['class_idx'].numpy()
            
            # Get batch image embeddings
            img_emb_batch = clipwrap.batch_image_embeddings(images)
            
            # Compute similarities for entire batch
            similarities_batch = np.dot(img_emb_batch, txt_emb.T)
            top_indices_batch = np.argsort(-similarities_batch, axis=1)
            
            predictions.extend(top_indices_batch)
            true_labels.extend(labels)
        
        # Calculate accuracies
        true_labels = np.array(true_labels)
        predictions = np.array(predictions)
        
        accuracies = {}
        for k in topk:
            # Vectorized accuracy calculation
            correct_mask = np.any(predictions[:, :k] == true_labels.reshape(-1, 1), axis=1)
            accuracies[f"top{k}"] = np.mean(correct_mask)
        
        results.append({
            "prompt": template,
            **accuracies,
            "total_samples": len(true_labels),
            "predictions": predictions,   # add this
            "true_labels": true_labels,   # add this
        })
    
    return pd.DataFrame(results)

def compute_clean_baseline(clipwrap, image_list, classes, templates):
    """
    Compute clean Top-1 and Top-5 accuracies for every template in one pass.

    Extracted so the caller can compute the baseline once and share it across
    all corruption calls, avoiding ~9× redundant GPU work.

    Args:
        clipwrap (CLIPWrapper): Initialized CLIP wrapper instance
        image_list (list): Image metadata dicts with 'path', 'class', 'class_idx'
        classes (list): Class names
        templates (list): Prompt templates

    Returns:
        dict: { template_str: {"top1": float, "top5": float} }
    """
    print("Computing clean baseline for all prompt templates (shared across corruptions)...")
    clean_dataset = ImageDataset(image_list)
    clean_results = {}

    for template in templates:
        text_list = [template.format(class_name) for class_name in classes]
        txt_emb = clipwrap.batch_text_embeddings(text_list)

        dataloader = DataLoader(clean_dataset, batch_size=clipwrap.batch_size,
                                shuffle=False, num_workers=MAX_WORKERS, pin_memory=False,
                                collate_fn=custom_collate_fn)

        correct_top1, correct_top5, total_samples = 0, 0, 0

        for batch in tqdm(dataloader, desc=f"Clean baseline – {template[:30]}…", leave=False):
            images = batch['image']
            labels = batch['class_idx'].numpy()

            img_emb_batch = clipwrap.batch_image_embeddings(images)
            similarities_batch = np.dot(img_emb_batch, txt_emb.T)
            top_indices_batch = np.argsort(-similarities_batch, axis=1)

            correct_top1 += np.sum(top_indices_batch[:, 0] == labels)
            correct_top5 += np.sum(
                np.any(top_indices_batch[:, :5] == labels.reshape(-1, 1), axis=1))
            total_samples += len(labels)

        clean_results[template] = {
            "top1": correct_top1 / total_samples,
            "top5": correct_top5 / total_samples,
        }

    return clean_results

# Example linear probe training function for additional analysis (not part of main zero-shot evaluation)
def train_linear_probe(clipwrap, train_images, classes):
    from sklearn.linear_model import LogisticRegression
    from data_loader import ImageDataset, custom_collate_fn
    from torch.utils.data import DataLoader
 
    dataset = ImageDataset(train_images)
    loader  = DataLoader(dataset, batch_size=clipwrap.batch_size,
                         shuffle=False, num_workers=0, collate_fn=custom_collate_fn)
    feats, labels = [], []
    for batch in tqdm(loader, desc="Extracting train features"):
        feats.append(clipwrap.batch_image_embeddings(batch["image"]))
        labels.extend(batch["class_idx"].numpy())
 
    feats_arr  = np.vstack(feats)
    labels_arr = np.array(labels)
 
    probe = LogisticRegression(max_iter=1000, C=0.1).fit(feats_arr, labels_arr)
 
    # FIX 2a: compute and return train-set clean accuracy alongside the probe
    train_clean_acc = np.mean(probe.predict(feats_arr) == labels_arr)
 
    return probe, train_clean_acc        # ← was: return probe

def probe_robustness_test(clipwrap, probe, image_list, corruption_name,
                          severities=SEVERITY_LEVELS, clean_acc=None):
    from data_loader import ImageDataset, custom_collate_fn
    from torch.utils.data import DataLoader

    # clean baseline — skip if caller already has it (avoids 9× redundant extraction)
    if clean_acc is None:
        clean_ds  = ImageDataset(image_list)
        loader    = DataLoader(clean_ds, batch_size=clipwrap.batch_size,
                               shuffle=False, num_workers=0, collate_fn=custom_collate_fn)
        feats, labels = [], []
        for batch in loader:
            feats.append(clipwrap.batch_image_embeddings(batch["image"]))
            labels.extend(batch["class_idx"].numpy())
        feats  = np.vstack(feats); labels = np.array(labels)
        clean_acc = np.mean(probe.predict(feats) == labels)

    results = []
    for sev in severities:
        corr_ds = ImageDataset(image_list, corruption_fn=CORRUPTIONS[corruption_name](sev))
        loader  = DataLoader(corr_ds, batch_size=clipwrap.batch_size,
                             shuffle=False, num_workers=0, collate_fn=custom_collate_fn)
        cf, cl = [], []
        for batch in loader:
            cf.append(clipwrap.batch_image_embeddings(batch["image"]))
            cl.extend(batch["class_idx"].numpy())
        corr_acc = np.mean(probe.predict(np.vstack(cf)) == np.array(cl))
        results.append({"corruption": corruption_name, "severity": sev,
                        "clean_top1": clean_acc, "corrupted_top1": corr_acc,
                        "robustness_drop_top1": clean_acc - corr_acc,
                        "clean_top5": clean_acc, "corrupted_top5": corr_acc, 
                        "robustness_drop_top5": clean_acc - corr_acc}) 
                        # "clean_top5": None, "corrupted_top5": None,
                        # "robustness_drop_top5": None})
    return pd.DataFrame(results)


def robustness_test(clipwrap, image_list, classes, templates, corruption_name,
                    severities=SEVERITY_LEVELS, clean_results=None):
    """
    Test CLIP robustness against image corruptions at various severity levels.

    Applies different corruption types (blur, noise, occlusion, etc.) at multiple
    severity levels and measures the performance drop compared to clean images.
    Includes early stopping if baseline accuracy is too low.

    Args:
        clipwrap (CLIPWrapper): Initialized CLIP wrapper instance
        image_list (list): List of image metadata dicts with 'path', 'class', 'class_idx'
        classes (list): List of class names
        templates (list): List of prompt templates to test
        corruption_name (str): Name of corruption type (key in CORRUPTIONS dict)
        severities (list): Severity levels to test (default: [1, 3, 5])
        clean_results (dict | None): Pre-computed clean baseline from
            ``compute_clean_baseline()``.  When provided the baseline pass is
            skipped entirely — pass this when calling robustness_test in a loop
            over multiple corruptions to avoid ~9× redundant GPU work.

    Returns:
        pd.DataFrame: Results with columns for corruption type, severity, prompt,
                     clean/corrupted accuracy, and robustness drops

    Example:
        cache = compute_clean_baseline(clipwrap, val_images, classes, templates)
        df = robustness_test(clipwrap, val_images, classes, templates,
                             'gaussian_blur', clean_results=cache)
    """
    results = []

    # --- Clean baseline: use caller-supplied cache or compute fresh ---
    if clean_results is None:
        clean_results = compute_clean_baseline(clipwrap, image_list, classes, templates)
    else:
        print(f"Using pre-computed clean baseline for {corruption_name} (skipping recompute).")

    # Early stopping: skip corruption if best baseline is already very low
    if max(clean_results[t]["top1"] for t in templates) < 0.3:  # If baseline is too low
        print(f"Skipping {corruption_name} - baseline too low ({clean_results[templates[0]]['top1']:.3f})")
        return pd.DataFrame()
    
    # Test corruptions in parallel
    def process_corruption_severity(args):
        severity, template = args
        corruption_fn = CORRUPTIONS[corruption_name](severity)
        
        # Create corrupted dataset
        corrupted_dataset = ImageDataset(image_list, corruption_fn=corruption_fn)
        dataloader = DataLoader(corrupted_dataset, batch_size=clipwrap.batch_size,
                      shuffle=False, num_workers=0,
                      collate_fn=custom_collate_fn)  # num_workers=0: avoids forking issues inside sequential GPU loop
        
        text_list = [template.format(class_name) for class_name in classes]
        txt_emb = clipwrap.batch_text_embeddings(text_list)
        
        correct_top1, correct_top5 = 0, 0
        total_samples = 0
        
        for batch in dataloader:
            images = batch['image']
            labels = batch['class_idx'].numpy()
            
            img_emb_batch = clipwrap.batch_image_embeddings(images)
            similarities_batch = np.dot(img_emb_batch, txt_emb.T)
            top_indices_batch = np.argsort(-similarities_batch, axis=1)
            
            correct_top1 += np.sum(top_indices_batch[:, 0] == labels)
            correct_top5 += np.sum(np.any(top_indices_batch[:, :5] == labels.reshape(-1, 1), axis=1))
            total_samples += len(labels)
        
        corrupted_top1 = correct_top1 / total_samples
        corrupted_top5 = correct_top5 / total_samples
        
        return {
            "corruption": corruption_name,
            "severity": severity,
            "prompt": template,
            "clean_top1": clean_results[template]["top1"],
            "corrupted_top1": corrupted_top1,
            "robustness_drop_top1": clean_results[template]["top1"] - corrupted_top1,
            "clean_top5": clean_results[template]["top5"],
            "corrupted_top5": corrupted_top5,
            "robustness_drop_top5": clean_results[template]["top5"] - corrupted_top5,
        }
    
    # Create argument combinations
    severity_template_combinations = [(sev, temp) for sev in severities for temp in templates]

    # Process sequentially — CUDA is not thread-safe; ThreadPoolExecutor caused
    # race conditions and redundant GPU work.
    batch_results = []

    for args in tqdm(severity_template_combinations, desc=f"Processing {corruption_name}", leave=False):
        try:
            result = process_corruption_severity(args)
            batch_results.append(result)
        except Exception as e:
            print(f"Error processing corruption: {e}")

        # Clear GPU cache after each combination
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return pd.DataFrame(batch_results)