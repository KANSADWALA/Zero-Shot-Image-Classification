"""
analysis.py
===========
Analysis utilities for CLIP Zero-Shot Robustness Analysis.

Visualization is fully delegated to visualization.py.
This module retains:
  - analyze_prompt_robustness()        – data + plot (via visualization.py)
  - plot_comprehensive_results()       – thin wrapper kept for back-compat
  - generate_enhanced_summary_report() – JSON report builder
  - memory_efficient_batch_processing()
  - progressive_corruption_testing()
  - quick_benchmark_run()
  - adaptive_testing_pipeline()
"""

import os
import numpy as np
import pandas as pd
import random
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import time

from config import SEVERITY_LEVELS, PROMPT_TEMPLATES, CORRUPTIONS
from zeroshot_eval import zero_shot_eval
from data_loader import ImageDataset, custom_collate_fn

# All plotting is handled here — import the full suite
from visualization.visualization import (
    plot_prompt_resilience,
    plot_comprehensive_results,        # re-exported for callers that import it from here
    run_all_visualizations,
)


# ---------------------------------------------------------------------------
# PUBLIC: kept for backward compatibility with main.py call sites
# ---------------------------------------------------------------------------

def analyze_prompt_robustness(df_robust, save_dir):
    """
    Compute and rank prompts by average robustness drop, then delegate
    the bar-chart to visualization.py.

    Args:
        df_robust (pd.DataFrame): robustness results with 'prompt' and
                                  'robustness_drop_top1' columns
        save_dir (str): directory to save the plot

    Returns:
        pd.Series: prompts sorted by average robustness drop (ascending)
    """
    return plot_prompt_resilience(df_robust, save_dir)


def generate_enhanced_summary_report(df_clean, df_robustness, summary_report,
                                     prompt_resilience):
    """
    Generate comprehensive analysis report with detailed resilience metrics.

    Args:
        df_clean (pd.DataFrame): clean evaluation results
        df_robustness (pd.DataFrame): robustness test results
        summary_report (dict): base summary report to enhance
        prompt_resilience (pd.Series): prompt resilience scores from
                                       analyze_prompt_robustness()

    Returns:
        dict: enhanced report with 'prompt_resilience_analysis' section
    """
    enhanced_report = summary_report.copy()

    if not df_robustness.empty and len(prompt_resilience) > 0:
        prompt_rankings = []
        for i, (prompt, avg_drop) in enumerate(prompt_resilience.items()):
            prompt_rankings.append({
                "rank": i + 1,
                "prompt": prompt,
                "average_robustness_drop": float(avg_drop),
                "resilience_score": float(1.0 - avg_drop),
                "resilience_category": (
                    "High"   if avg_drop < 0.10 else
                    "Medium" if avg_drop < 0.20 else
                    "Low"
                ),
            })

        corruption_resilience = {}
        for corruption in df_robustness["corruption"].unique():
            corruption_data = df_robustness[df_robustness["corruption"] == corruption]
            cp_perf = (corruption_data
                       .groupby("prompt")["robustness_drop_top1"]
                       .mean()
                       .sort_values())
            corruption_resilience[corruption] = {
                "most_resilient_prompt":  cp_perf.index[0],
                "best_resilience_drop":   float(cp_perf.iloc[0]),
                "worst_resilience_drop":  float(cp_perf.iloc[-1]),
                "ranking": [
                    {"prompt": p, "robustness_drop": float(d)}
                    for p, d in cp_perf.items()
                ],
            }

        top_resilient_prompts = prompt_rankings[:min(5, len(prompt_rankings))]

        statistical_insights = {
            "total_prompts_tested":               len(prompt_resilience),
            "total_corruptions_tested":           len(df_robustness["corruption"].unique()),
            "average_clean_accuracy":             float(df_clean["top1"].mean()),
            "average_robustness_drop_all_prompts": float(df_robustness["robustness_drop_top1"].mean()),
            "std_robustness_drop":                float(df_robustness["robustness_drop_top1"].std()),
            "best_worst_gap":                     float(prompt_resilience.iloc[-1] - prompt_resilience.iloc[0]),
        }

        recommendations = []
        if prompt_rankings:
            best = prompt_rankings[0]
            recommendations.append({
                "type":           "best_overall",
                "recommendation": f"Use '{best['prompt']}' for general robustness",
                "rationale":      f"Lowest avg robustness drop: {best['average_robustness_drop']:.3f}",
            })
            for corruption, data in corruption_resilience.items():
                recommendations.append({
                    "type":           "corruption_specific",
                    "corruption":     corruption,
                    "recommendation": f"For {corruption}, use '{data['most_resilient_prompt']}'",
                    "rationale":      f"Robustness drop: {data['best_resilience_drop']:.3f}",
                })

        enhanced_report["prompt_resilience_analysis"] = {
            "overview": {
                "most_resilient_prompt":  top_resilient_prompts[0]["prompt"]           if top_resilient_prompts else "N/A",
                "best_resilience_score":  top_resilient_prompts[0]["resilience_score"] if top_resilient_prompts else 0,
                "least_resilient_prompt": prompt_rankings[-1]["prompt"]                if prompt_rankings       else "N/A",
                "worst_resilience_score": prompt_rankings[-1]["resilience_score"]      if prompt_rankings       else 0,
            },
            "top_resilient_prompts":         top_resilient_prompts,
            "complete_prompt_ranking":        prompt_rankings,
            "corruption_specific_resilience": corruption_resilience,
            "statistical_summary":            statistical_insights,
            "recommendations":                recommendations,
        }

    return enhanced_report


# ---------------------------------------------------------------------------
# OPTIMIZATION UTILITIES
# ---------------------------------------------------------------------------

def memory_efficient_batch_processing(clipwrap, batch_size=None):
    """Adjust batch size based on available GPU memory."""
    if batch_size is None:
        batch_size = clipwrap.batch_size
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory
        if gpu_memory < 4e9:
            batch_size = max(1, batch_size // 4)
        elif gpu_memory < 8e9:
            batch_size = max(1, batch_size // 2)
    return batch_size


def progressive_corruption_testing(clipwrap, image_list, classes, templates,
                                   corruption_name, max_samples_per_severity=500,
                                   clean_results=None):
    """
    Test corruptions progressively with early stopping on severe degradation.

    Iterates over ALL supplied templates at every severity level so the
    per-prompt resilience ranking is meaningful.  Accepts an optional
    pre-computed clean baseline dict (same format as ``compute_clean_baseline``
    returns) to avoid redundant GPU work when called in a loop.

    Returns:
        pd.DataFrame: columns match ``robustness_test`` output —
            'corruption', 'severity', 'prompt',
            'clean_top1', 'corrupted_top1', 'robustness_drop_top1',
            'samples_tested'
    """
    # --- Step 1: clean baseline (compute once, or reuse caller-supplied cache) ---
    if clean_results is None:
        from zeroshot_eval import compute_clean_baseline
        print(f"Computing clean baseline for progressive testing of {corruption_name}…")
        clean_results = compute_clean_baseline(clipwrap, image_list, classes, templates)
    else:
        print(f"Using pre-computed clean baseline for {corruption_name}.")

    results = []

    for severity in SEVERITY_LEVELS:
        print(f"Testing {corruption_name} severity {severity}…")

        sample_size = min(len(image_list), max_samples_per_severity)
        test_images = random.sample(image_list, sample_size)

        corruption_fn = CORRUPTIONS[corruption_name](severity)
        corrupted_dataset = ImageDataset(test_images, corruption_fn=corruption_fn)

        batch_size = memory_efficient_batch_processing(clipwrap)
        dataloader = DataLoader(corrupted_dataset, batch_size=batch_size,
                                shuffle=False, num_workers=0,
                                collate_fn=custom_collate_fn)

        early_stop_count = 0

        # --- Step 2: evaluate every template at this severity ---
        for template in templates:
            text_list = [template.format(cls) for cls in classes]
            txt_emb = clipwrap.batch_text_embeddings(text_list)

            correct_top1 = 0
            total_samples = 0

            for batch in tqdm(dataloader,
                              desc=f"Severity {severity} / {template[:25]}…",
                              leave=False):
                try:
                    images = batch["image"]
                    labels = batch["class_idx"].numpy()
                    img_emb = clipwrap.batch_image_embeddings(images)
                    sims = np.dot(img_emb, txt_emb.T)
                    preds = np.argmax(sims, axis=1)
                    correct_top1 += np.sum(preds == labels)
                    total_samples += len(labels)
                except Exception as e:
                    print(f"  Batch error: {e}")
                    continue

            if total_samples > 0:
                accuracy = correct_top1 / total_samples
                clean_acc = clean_results[template]["top1"]
                results.append({
                    "corruption":          corruption_name,
                    "severity":            severity,
                    "prompt":              template,
                    "clean_top1":          clean_acc,
                    "corrupted_top1":      accuracy,
                    "robustness_drop_top1": clean_acc - accuracy,
                    "samples_tested":      total_samples,
                })
                if accuracy < 0.1:
                    early_stop_count += 1

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if early_stop_count == len(templates):
            print(f"  Early stopping for {corruption_name} at severity {severity}")
            break

    return pd.DataFrame(results)


def quick_benchmark_run(clipwrap, val_images, classes, num_samples=1000):
    """
    Quick throughput benchmark.

    Returns:
        tuple: (df_benchmark, processing_time_seconds, samples_per_second)
    """
    print("Running quick benchmark…")
    benchmark_images = random.sample(val_images, min(num_samples, len(val_images)))
    benchmark_templates = PROMPT_TEMPLATES[:3]
    benchmark_dataset = ImageDataset(benchmark_images)

    t0 = time.time()
    df_benchmark = zero_shot_eval(clipwrap, benchmark_dataset, classes, benchmark_templates)
    processing_time = time.time() - t0
    samples_per_second = (len(benchmark_images) * len(benchmark_templates)) / processing_time

    print(f"Benchmark: {len(benchmark_images)} imgs x {len(benchmark_templates)} prompts"
          f" | {processing_time:.2f}s | {samples_per_second:.1f} samp/s")
    return df_benchmark, processing_time, samples_per_second


def adaptive_testing_pipeline(clipwrap, val_images, classes):
    """
    Adaptive pipeline: benchmarks speed, then scales test scope.

    Returns:
        tuple: (templates_to_test, corruptions_to_test, eval_images, benchmark_tuple)
    """
    print("Starting adaptive testing pipeline…")
    benchmark_tuple = quick_benchmark_run(clipwrap, val_images, classes)
    _, _, speed = benchmark_tuple

    if speed > 100:
        print("High performance – full evaluation")
        templates_to_test   = PROMPT_TEMPLATES
        corruptions_to_test = list(CORRUPTIONS.keys())
        samples_per_test    = len(val_images)
    elif speed > 50:
        print("Medium performance – balanced evaluation")
        templates_to_test   = PROMPT_TEMPLATES[:10]
        corruptions_to_test = list(CORRUPTIONS.keys())[:7]
        samples_per_test    = min(3500, len(val_images))
    else:
        print("Lower performance – efficient evaluation")
        templates_to_test   = PROMPT_TEMPLATES[:8]
        corruptions_to_test = list(CORRUPTIONS.keys())[:6]
        samples_per_test    = min(2000, len(val_images))

    eval_images = random.sample(val_images, samples_per_test)
    return templates_to_test, corruptions_to_test, eval_images, benchmark_tuple