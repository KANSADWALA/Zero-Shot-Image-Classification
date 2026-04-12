# Importing dependencies
import os
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
import json
import torch
from torch.utils.data import DataLoader as _DL

from config import (MAX_WORKERS, DEVICE, BATCH_SIZE, DATASET_NAME, 
                           TRAIN_DIR, VAL_DIR, TEST_DIR, RESULTS_DIR, PROMPT_TEMPLATES, CORRUPTIONS)
from data_setup import setup_cifar100
from data_loader import custom_collate_fn, load_images_parallel, ImageDataset
from clip_wrapper import CLIPWrapper
from zeroshot_eval import zero_shot_eval, robustness_test, compute_clean_baseline
from analysis import (adaptive_testing_pipeline, progressive_corruption_testing,
                             plot_comprehensive_results, analyze_prompt_robustness,
                             generate_enhanced_summary_report)
from visualization.visualization import run_all_visualizations

# -------------------
# ENHANCED MAIN WITH ADAPTIVE FEATURES
# -------------------
def main(adaptive_mode=True, force_full_evaluation=False):
    """
    Main execution function for comprehensive zero-shot robustness analysis.
    
    Orchestrates the complete pipeline:
    1. Dataset setup and loading (CIFAR-100)
    2. CLIP model initialization
    3. Zero-shot evaluation on clean images
    4. Robustness testing with multiple corruptions
    5. Analysis and report generation
    
    Args:
        adaptive_mode (bool): Enable adaptive testing that adjusts scope based on
                            system performance (default: True)
        force_full_evaluation (bool): Use all prompts/corruptions if True,
                                    regardless of system performance (default: False)
    
    Returns:
        tuple: (enhanced_summary_dict, df_clean, df_robustness) or (None, None, None) on error
    
    Output files created in RESULTS_DIR:
        - clean_performance.csv: Zero-shot results per prompt
        - robustness_results.csv: Corruption robustness test results
        - {mode}_summary.json: Execution summary
        - {mode}_comprehensive_resilience_analysis.json: Detailed resilience analysis
        - *.png: Visualizations (prompt performance, severity curves, heatmaps)
    
    Example:
        summary, df_clean, df_robust = main(adaptive_mode=False, force_full_evaluation=True)
    """
    import time
    
    print("Starting Optimized Zero-Shot Vision-Language Research...")
    print(f"Device: {DEVICE}")
    print(f"Adaptive mode: {'Enabled' if adaptive_mode else 'Disabled'}")
    
    start_total_time = time.time()
    
    # System setup with error handling
    try:
        # Set multiprocessing start method for CUDA compatibility
        if torch.cuda.is_available():
            torch.multiprocessing.set_start_method('spawn', force=True)
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
            print(f"Batch size: {BATCH_SIZE}")
            print(f"Max workers: {MAX_WORKERS}")
        
        # 1. Dataset setup
        print("Setting up dataset...")
        classes = setup_cifar100()
        print(f"Dataset prepared with {len(classes)} classes")
        
        # 2. Load data — train_images not needed for eval, skip loading it
        print("Loading datasets...")
        val_images, _ = load_images_parallel(VAL_DIR)
        test_images, _ = load_images_parallel(TEST_DIR)
        # Load train count cheaply without reading every file
        train_count = sum(
            len(os.listdir(os.path.join(TRAIN_DIR, c)))
            for c in os.listdir(TRAIN_DIR)
            if os.path.isdir(os.path.join(TRAIN_DIR, c))
        )
        print(f"Loaded: {train_count} train (metadata only), {len(val_images)} val, {len(test_images)} test images")
        
        # 3. Initialize optimized CLIP
        print("Initializing optimized CLIP...")
        clipwrap = CLIPWrapper()
        print("CLIP model loaded and optimized")

        # Train linear probe
        print("Training linear probe for comparison...")
        train_images, _ = load_images_parallel(TRAIN_DIR)
        from zeroshot_eval import train_linear_probe, probe_robustness_test
        probe, probe_train_acc = train_linear_probe(clipwrap, train_images, classes)
        del train_images  # free memory
        # Note: probe_val_acc (on the actual eval set) is computed after eval_images
        # is determined in step 4 below — saved there to linear_probe_clean_performance.csv
        
        # 4. Determine testing strategy (adaptive or standard)
        if adaptive_mode and not force_full_evaluation:
            print("Running adaptive testing pipeline...")
            templates_to_test, corruptions_to_test, eval_images, benchmark_results = \
                adaptive_testing_pipeline(clipwrap, val_images, classes)

            print(f"Adaptive configuration:")
            print(f"  Templates to test: {len(templates_to_test)}")
            print(f"  Corruptions to test: {len(corruptions_to_test)}")
            print(f"  Images for testing: {len(eval_images)}")
        else:
            print("Using standard/full evaluation mode...")
            templates_to_test = PROMPT_TEMPLATES
            corruptions_to_test = list(CORRUPTIONS.keys())

            if force_full_evaluation:
                eval_images = val_images[:3000]  # Fixed: comment and slice now agree
                print(f"Full evaluation with {len(eval_images)} images")
            else:
                # Use subset for faster testing
                eval_images = val_images[:2000]
                corruptions_to_test = corruptions_to_test[:4]  # Test first 4 corruptions
                print(f"Standard evaluation with {len(eval_images)} images and {len(corruptions_to_test)} corruptions")

            benchmark_results = None
        
        # 5. Zero-shot evaluation
        print("Evaluating zero-shot performance...")
        val_dataset = ImageDataset(eval_images)
        df_clean = zero_shot_eval(clipwrap, val_dataset, classes, templates_to_test)
        # Bug 2.2 fix: drop raw prediction arrays before saving — numpy arrays
        # serialise as broken repr strings in CSV and corrupt reload in run_visualize.py
        df_clean.drop(columns=["predictions", "true_labels"], errors="ignore")\
                .to_csv(os.path.join(RESULTS_DIR, "clean_performance.csv"), index=False)
        print("Clean evaluation completed")

        # Bug 1.1 fix: evaluate probe on the same val set used for CLIP (not train set).
        # probe_train_acc is inflated because the probe was fitted on those features.
        print("Evaluating probe on val set for fair comparison...")
        _val_ds     = ImageDataset(eval_images)
        _val_loader = _DL(_val_ds, batch_size=clipwrap.batch_size,
                          shuffle=False, num_workers=0, collate_fn=custom_collate_fn)
        _vf, _vl = [], []
        for _b in _val_loader:
            _vf.append(clipwrap.batch_image_embeddings(_b["image"]))
            _vl.extend(_b["class_idx"].numpy())
        import numpy as _np
        probe_val_acc = float(_np.mean(probe.predict(_np.vstack(_vf)) == _np.array(_vl)))
        del _vf, _vl, _val_ds, _val_loader
        pd.DataFrame([{
            "model": "linear_probe",
            "top1":  round(probe_val_acc, 6),
            "top5":  None,
            "note":  "Logistic regression on CLIP ViT-B/32 features, evaluated on val set"
        }]).to_csv(os.path.join(RESULTS_DIR, "linear_probe_clean_performance.csv"), index=False)
        print(f"Probe val accuracy: {probe_val_acc:.4f} → saved to linear_probe_clean_performance.csv")

        # Free cached text embeddings from clean eval before robustness phase
        clipwrap.clear_text_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # 6. Robustness testing
        print("Starting robustness testing...")

        # FIX 1: Use ALL templates so every prompt gets a robustness score.
        # Restricting to top-3 made the resilience ranking meaningless
        # (best-worst gap was < 0.007 in the previous run).
        top_prompts = templates_to_test

        # Bug 2.1 fix: derive shared baseline directly from df_clean — zero_shot_eval
        # already computed per-prompt top1/top5 on eval_images; running
        # compute_clean_baseline() again would be a full redundant GPU pass.
        print("Deriving shared clean baseline from df_clean (no extra GPU pass)...")
        shared_clean_baseline = {
            row["prompt"]: {"top1": row["top1"], "top5": row["top5"]}
            for _, row in df_clean.iterrows()
        }

        baseline_rows = [
            {"prompt": t, "top1": round(v["top1"], 6), "top5": round(v["top5"], 6)}
            for t, v in shared_clean_baseline.items()
        ]
        pd.DataFrame(baseline_rows).to_csv(
            os.path.join(RESULTS_DIR, "clean_baseline_cache.csv"), index=False)
        print("Clean baseline cached to clean_baseline_cache.csv")

        robust_dfs = []

        for corruption_name in corruptions_to_test:
            print(f"Testing {corruption_name}...")
            try:
                if adaptive_mode:
                    # Use progressive testing for adaptive mode
                    df_corr = progressive_corruption_testing(
                        clipwrap, eval_images, classes,
                        top_prompts, corruption_name,
                        clean_results=shared_clean_baseline)
                else:
                    # Use standard robustness testing with shared clean baseline
                    df_corr = robustness_test(
                        clipwrap, eval_images, classes,
                        top_prompts, corruption_name,
                        clean_results=shared_clean_baseline)

                if not df_corr.empty:
                    robust_dfs.append(df_corr)

                # Probe robustness — pass pre-computed clean val accuracy so
                # probe_robustness_test does not re-extract features on the clean
                # set for every corruption (Bug 1.2 fix)
                df_probe = probe_robustness_test(
                    clipwrap, probe, eval_images, corruption_name,
                    clean_acc=probe_val_acc)
                df_probe["prompt"] = "linear_probe"
                robust_dfs.append(df_probe)

                # Clear GPU cache after each corruption
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            except Exception as e:
                print(f"Error testing {corruption_name}: {e}")
                continue
        
        # Combine robustness results
        if robust_dfs:
            df_robustness = pd.concat(robust_dfs, ignore_index=True)
            df_robustness.to_csv(os.path.join(RESULTS_DIR, "robustness_results.csv"), index=False)
            print("Robustness testing completed")
        else:
            print("No robustness results generated")
            df_robustness = pd.DataFrame()
        
        # 7. Generate comprehensive analysis
        print("Generating comprehensive analysis...")

        # Run the full visualization suite (all improved + new plots)
        prompt_resilience = run_all_visualizations(df_clean, df_robustness, RESULTS_DIR, classes=classes)
        
        # 8. Generate final comprehensive report
        print("Generating comprehensive report...")
        
        total_time = time.time() - start_total_time
        
        summary_report = {
            "execution_info": {
                "total_time_minutes": total_time / 60,
                "adaptive_mode": adaptive_mode,
                "force_full_evaluation": force_full_evaluation,
                "templates_tested": len(templates_to_test),
                "corruptions_tested": len(corruptions_to_test),
                "images_per_test": len(eval_images)
            },
            "optimization_settings": {
                "batch_size": BATCH_SIZE,
                "max_workers": MAX_WORKERS,
                "device": DEVICE,
                "mixed_precision": DEVICE == "cuda"
            },
            "dataset_info": {
                "name": DATASET_NAME,
                "num_classes": len(classes),
                "train_samples": train_count,
                "val_samples": len(val_images),
                "test_samples": len(test_images),
                "eval_samples_used": len(eval_images)
            },
            "best_clean_performance": {
                "prompt": df_clean.loc[df_clean['top1'].idxmax(), 'prompt'],
                "top1_accuracy": df_clean['top1'].max(),
                "top5_accuracy": df_clean.loc[df_clean['top1'].idxmax(), 'top5']
            }
        }

        # Add benchmark results if available
        # adaptive_testing_pipeline returns (templates, corruptions, images, (df, time, speed))
        # benchmark_results is that inner 3-tuple: (df_benchmark, processing_time, samples_per_second)
        if benchmark_results is not None:
            try:
                _df_bench, processing_time, samples_per_second = benchmark_results
                summary_report["benchmark_info"] = {
                    "samples_per_second": samples_per_second,
                    "benchmark_time": processing_time
                }
            except (TypeError, ValueError):
                summary_report["benchmark_info"] = {
                    "samples_per_second": "N/A",
                    "benchmark_time": "N/A"
                }

        # Add robustness analysis if available
        if not df_robustness.empty:
            summary_report.update({
                "robustness_analysis": {
                    "most_robust_prompt": prompt_resilience.index[0] if len(prompt_resilience) > 0 else "N/A",
                    "avg_robustness_drop": df_robustness['robustness_drop_top1'].mean(),
                    "tested_corruptions": corruptions_to_test
                },
                "corruption_ranking": df_robustness.groupby('corruption')['robustness_drop_top1'].mean().sort_values().to_dict()
            })
        
        # Generate enhanced summary with resilience analysis
        enhanced_summary = generate_enhanced_summary_report(df_clean, df_robustness, summary_report, prompt_resilience)
        
        # 9. Save results
        mode_suffix = "adaptive" if adaptive_mode else "standard"
        
        with open(os.path.join(RESULTS_DIR, f"{mode_suffix}_summary.json"), 'w') as f:
            json.dump(summary_report, f, indent=2)
        
        with open(os.path.join(RESULTS_DIR, f"{mode_suffix}_comprehensive_resilience_analysis.json"), 'w') as f:
            json.dump(enhanced_summary, f, indent=2)
        
        # 10. Print final report
        print("\n" + "="*70)
        print("OPTIMIZED ZERO-SHOT RESEARCH COMPLETED!")
        print("="*70)
        print(f"Execution time: {total_time/60:.1f} minutes")
        print(f"Mode: {'Adaptive' if adaptive_mode else 'Standard'}")
        print(f"Best Clean Performance: {summary_report['best_clean_performance']['top1_accuracy']:.3f}")
        print(f"Best Prompt: {summary_report['best_clean_performance']['prompt'][:50]}...")
        
        if not df_robustness.empty and "prompt_resilience_analysis" in enhanced_summary:
            resilience_info = enhanced_summary["prompt_resilience_analysis"]["overview"]
            print(f"Most Resilient Prompt: {resilience_info['most_resilient_prompt'][:50]}...")
            print(f"Best Resilience Score: {resilience_info['best_resilience_score']:.3f}")
            print(f"Total Prompts Analyzed: {enhanced_summary['prompt_resilience_analysis']['statistical_summary']['total_prompts_tested']}")
        
        print(f"Results saved to: {RESULTS_DIR}")
        print(f"Detailed analysis: {mode_suffix}_comprehensive_resilience_analysis.json")
        print("="*70)
        
        return enhanced_summary, df_clean, df_robustness
            
    except Exception as e:
        print(f"Error in main execution: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None


# -------------------
# EXECUTION
# -------------------
if __name__ == "__main__":
    import time
    
    # Configuration options - MODIFIED FOR COMPREHENSIVE TESTING
    ADAPTIVE_MODE = False         # Disable adaptive mode for full testing
    FORCE_FULL_EVAL = True        # Force comprehensive evaluation
    
    print("Starting execution...")
    
    if FORCE_FULL_EVAL:
        print("Running FULL evaluation mode (all prompts, all corruptions)...")
        results = main(adaptive_mode=False, force_full_evaluation=True)
    elif ADAPTIVE_MODE:
        print("Running ADAPTIVE mode (performance-based optimization)...")
        results = main(adaptive_mode=True, force_full_evaluation=False)
    else:
        print("Running STANDARD optimized mode...")
        results = main(adaptive_mode=False, force_full_evaluation=False)
    
    print("Execution completed!")