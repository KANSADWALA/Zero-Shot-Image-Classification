# Importing dependencies
import os
import json
import time
import random
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch

from config import (MAX_WORKERS, DEVICE, BATCH_SIZE, DATASET_NAME, SEED,
                    TRAIN_DIR, VAL_DIR, TEST_DIR, RESULTS_DIR, PROMPT_TEMPLATES,
                    PROMPT_ENSEMBLES, CORRUPTIONS, SEVERITY_LEVELS, EVAL_SPLIT,
                    EVAL_SAMPLES_PER_CLASS, MODEL_NAMES, model_slug, N_BOOTSTRAP,
                    RUN_CUSTOM_SUITE, RUN_CIFAR100C, CIFAR100C_INCLUDE_EXTRA,
                    FORCE_RERUN, EMBEDDING_CACHE)
from data_setup import setup_cifar100
from data_loader import (load_images_parallel, stratified_subset, sort_by_file_index,
                         build_corruption, ArrayImageDataset)
from clip_wrapper import CLIPWrapper
from zeroshot_eval import (extract_image_embeddings, train_linear_probe,
                           build_classifiers, evaluate_embeddings, bootstrap_weights,
                           clean_performance_table, run_robustness_suite, PROBE_NAME)
from analysis import generate_enhanced_summary_report
from visualization.visualization import run_all_visualizations
import cifar100c
import stats_tests
import model_comparison

CUSTOM_SUITE = "custom"       # albumentations suite from config.CORRUPTIONS
C_SUITE      = "cifar100c"    # CIFAR-100-C benchmark
SUMMARY_FILE = "standard_summary.json"


def set_seed(seed=SEED):
    """Seed every RNG the pipeline touches so a run can be reproduced."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def suite_dir(model_name, suite):
    """results/<model>/ for the custom suite, results/<model>/cifar100c/ for CIFAR-100-C."""
    base = os.path.join(RESULTS_DIR, model_slug(model_name))
    return base if suite == CUSTOM_SUITE else os.path.join(base, C_SUITE)


def suite_done(model_name, suite):
    return os.path.exists(os.path.join(suite_dir(model_name, suite), SUMMARY_FILE))


# ---------------------------------------------------------------------------
# CONDITION GENERATORS
# ---------------------------------------------------------------------------

def custom_conditions(clipwrap, eval_images):
    """Yield (corruption, severity, embeddings, labels) for the albumentations suite."""
    for corruption_name in CORRUPTIONS:
        print(f"Testing {corruption_name}...")
        for severity in SEVERITY_LEVELS:
            emb, labels = extract_image_embeddings(
                clipwrap, eval_images,
                corruption_fn=build_corruption(corruption_name, severity),
                desc=f"{corruption_name} s{severity}")
            yield corruption_name, severity, emb, labels
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def cached_embeddings(clipwrap, name, compute):
    """Load (embeddings, labels) saved under ``name`` for this model, or compute and save them."""
    path = os.path.join(EMBEDDING_CACHE, model_slug(clipwrap.model_name), f"{name}.npz")
    if os.path.exists(path):
        with np.load(path) as z:
            return z["emb"].astype(np.float32), z["labels"]
    emb, labels = compute()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # float16 is what the half-precision model outputs, so nothing is lost on GPU
    np.savez(path + ".tmp.npz", emb=emb.astype(np.float16), labels=labels)
    os.replace(path + ".tmp.npz", path)      # never leaves a half-written file
    return emb, labels


def cifar100c_conditions(clipwrap, classes, corruption_names, labels):
    """Yield (corruption, severity, embeddings, labels) for CIFAR-100-C."""
    for corruption_name in corruption_names:
        print(f"Testing CIFAR-100-C {corruption_name}...")
        for severity in range(1, cifar100c.N_SEVERITIES + 1):
            emb, lab = cached_embeddings(
                clipwrap, f"cifar100c_{corruption_name}_s{severity}",
                lambda: extract_image_embeddings(
                    clipwrap,
                    dataset=ArrayImageDataset(cifar100c.load_corruption(corruption_name, severity),
                                              labels, classes),
                    desc=f"{corruption_name} s{severity}"))
            yield corruption_name, severity, emb, lab
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# ONE SUITE FOR ONE MODEL
# ---------------------------------------------------------------------------

def run_suite(model_name, suite, out_dir, classes, classifiers, probe,
              clean_emb, clean_labels, conditions, corruption_names,
              dataset_info, eval_note, start_time):
    """
    Clean evaluation + robustness suite + reports for one model.

    Writes into ``out_dir``: clean_performance.csv, clean_baseline_cache.csv,
    linear_probe_clean_performance.csv, robustness_results.csv,
    prompt_summary.csv, the PNG figures, the two summary JSON files and the
    stats_* files.
    """
    os.makedirs(out_dir, exist_ok=True)
    weights = bootstrap_weights(len(clean_labels), N_BOOTSTRAP) if N_BOOTSTRAP else None

    # --- Clean evaluation (templates, ensembles, probe) on the same images ---
    print("Evaluating zero-shot performance...")
    clean_eval = evaluate_embeddings(clean_emb, clean_labels, classifiers, probe)
    df_clean = clean_performance_table(clean_eval, weights)
    df_clean["true_labels"] = [np.asarray(clean_labels)] * len(df_clean)
    df_clean.drop(columns=["predictions", "true_labels"])\
            .to_csv(os.path.join(out_dir, "clean_performance.csv"), index=False)
    df_clean[["prompt", "top1", "top5"]].round(6)\
            .to_csv(os.path.join(out_dir, "clean_baseline_cache.csv"), index=False)

    probe_clean = {"top1": float(clean_eval[PROBE_NAME]["top1"].mean()),
                   "top5": float(clean_eval[PROBE_NAME]["top5"].mean())}
    probe_row = {"model": PROBE_NAME,
                 "top1": round(probe_clean["top1"], 6),
                 "top5": round(probe_clean["top5"], 6)}
    if weights is not None:
        boot = weights @ clean_eval[PROBE_NAME]["top1"].astype(np.float64)
        probe_row["top1_ci_low"], probe_row["top1_ci_high"] = \
            [round(float(v), 6) for v in np.percentile(boot, [2.5, 97.5])]
    probe_row["note"] = (f"Logistic regression on {model_name} image features, "
                         f"trained on train split with C={probe.C} chosen on val, evaluated on {eval_note}")
    pd.DataFrame([probe_row]).to_csv(
        os.path.join(out_dir, "linear_probe_clean_performance.csv"), index=False)
    print(f"Probe accuracy: top1={probe_clean['top1']:.4f} top5={probe_clean['top5']:.4f}")

    # --- Robustness ---
    print("Starting robustness testing...")
    df_robustness, df_summary = run_robustness_suite(
        conditions, classifiers, clean_eval, probe=probe, weights=weights)
    df_robustness.to_csv(os.path.join(out_dir, "robustness_results.csv"), index=False)
    df_summary.to_csv(os.path.join(out_dir, "prompt_summary.csv"), index=False)
    print("Robustness testing completed")

    df_robust_clip  = df_robustness[df_robustness["prompt"] != PROBE_NAME]
    df_robust_probe = df_robustness[df_robustness["prompt"] == PROBE_NAME]

    # --- Figures (a plotting problem must not lose the numbers saved above) ---
    print("Generating visualizations...")
    try:
        prompt_resilience = run_all_visualizations(
            df_clean, df_robustness, out_dir, classes=classes, model_label=model_name)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[WARN] Visualization failed ({e}); CSV results are saved. "
              f"Re-run with: python run_visualize.py --results_dir \"{out_dir}\"")
        prompt_resilience = (df_robust_clip.groupby("prompt")["robustness_drop_top1"]
                             .mean().sort_values())

    # --- Summary report ---
    best = df_clean.loc[df_clean["top1"].idxmax()]
    clip_summary = df_summary[df_summary["kind"] != "linear_probe"]
    best_corr = clip_summary.loc[clip_summary["mean_corrupted_top1"].idxmax()]
    summary_report = {
        "execution_info": {
            "model": model_name,
            "suite": suite,
            "elapsed_minutes": (time.time() - start_time) / 60,
            "templates_tested": len(PROMPT_TEMPLATES),
            "ensembles_tested": list(PROMPT_ENSEMBLES),
            "corruptions_tested": len(corruption_names),
            "severity_levels": sorted(int(s) for s in df_robustness["severity"].unique()),
            "images_per_test": int(len(clean_labels)),
            "bootstrap_resamples": N_BOOTSTRAP,
            "seed": SEED,
        },
        "optimization_settings": {
            "batch_size": BATCH_SIZE,
            "max_workers": MAX_WORKERS,
            "device": DEVICE,
            "mixed_precision": DEVICE == "cuda",
        },
        "dataset_info": dataset_info,
        "best_clean_performance": {
            "prompt": best["prompt"],
            "top1_accuracy": float(best["top1"]),
            "top5_accuracy": float(best["top5"]),
        },
        "linear_probe_clean_performance": {
            "top1_accuracy": probe_clean["top1"],
            "top5_accuracy": probe_clean["top5"],
        },
        "robustness_analysis": {
            "smallest_drop_prompt": prompt_resilience.index[0] if len(prompt_resilience) > 0 else "N/A",
            "best_prompt_under_corruption": best_corr["prompt"],
            "best_mean_corrupted_top1": float(best_corr["mean_corrupted_top1"]),
            "avg_robustness_drop": float(df_robust_clip["robustness_drop_top1"].mean()),
            "tested_corruptions": list(corruption_names),
        },
        "corruption_ranking": df_robust_clip.groupby("corruption")["robustness_drop_top1"]
                                            .mean().sort_values().to_dict(),
        "linear_probe_robustness": {
            "avg_robustness_drop": float(df_robust_probe["robustness_drop_top1"].mean()),
            "corruption_ranking": df_robust_probe.groupby("corruption")["robustness_drop_top1"]
                                                 .mean().sort_values().to_dict(),
        },
    }
    enhanced_summary = generate_enhanced_summary_report(
        df_clean, df_robustness, summary_report, prompt_resilience)

    with open(os.path.join(out_dir, "standard_comprehensive_resilience_analysis.json"), "w") as f:
        json.dump(enhanced_summary, f, indent=2)

    # --- Significance tests ---
    try:
        stats_tests.run(out_dir)
    except Exception as e:
        print(f"[WARN] Statistical tests failed ({e}); run python stats_tests.py later.")

    # Written last: its presence marks this model/suite as finished (resume)
    with open(os.path.join(out_dir, SUMMARY_FILE), "w") as f:
        json.dump(summary_report, f, indent=2)

    print(f"  Best clean prompt:       {best['prompt']}  ({best['top1']:.3f})")
    print(f"  Best under corruption:   {best_corr['prompt']}  ({best_corr['mean_corrupted_top1']:.3f})")
    print(f"  Results saved to:        {out_dir}")
    return summary_report


# ---------------------------------------------------------------------------
# ONE MODEL
# ---------------------------------------------------------------------------

def evaluate_model(model_name, classes, train_images, val_images, eval_images, test_ordered,
                   dataset_info, c_names, c_labels):
    need_custom = RUN_CUSTOM_SUITE and (FORCE_RERUN or not suite_done(model_name, CUSTOM_SUITE))
    need_c      = RUN_CIFAR100C and bool(c_names) and (FORCE_RERUN or not suite_done(model_name, C_SUITE))
    if not (need_custom or need_c):
        print(f"\n[{model_name}] results already exist, skipping "
              f"(set FORCE_RERUN = True in config.py to recompute).")
        return

    print("\n" + "=" * 70)
    print(f"MODEL: {model_name}")
    print("=" * 70)
    start_time = time.time()
    set_seed(SEED)
    model_dir = suite_dir(model_name, CUSTOM_SUITE)
    os.makedirs(model_dir, exist_ok=True)

    clipwrap = CLIPWrapper(model_name)
    try:
        # Linear probe on the train split (cached so a resumed run does not refit)
        import joblib
        probe_path = os.path.join(model_dir, "linear_probe.joblib")
        if os.path.exists(probe_path) and not FORCE_RERUN:
            probe = joblib.load(probe_path)
            print("Loaded cached linear probe")
        else:
            print("Training linear probe for comparison...")
            splits = [cached_embeddings(clipwrap, split, lambda: extract_image_embeddings(
                          clipwrap, images, desc=f"Encoding {split}"))
                      for split, images in (("train", train_images), ("val", val_images))]
            probe, val_acc = train_linear_probe(*splits[0], *splits[1])
            joblib.dump(probe, probe_path)
            pd.DataFrame({"C": list(val_acc), "val_top1": list(val_acc.values())}).to_csv(
                os.path.join(model_dir, "linear_probe_tuning.csv"), index=False)
            print(f"Chosen C={probe.C} (validation accuracy {max(val_acc.values()):.4f})")

        classifiers = build_classifiers(clipwrap, classes, PROMPT_TEMPLATES, PROMPT_ENSEMBLES)
        print(f"Text classifiers: {len(PROMPT_TEMPLATES)} templates + {len(PROMPT_ENSEMBLES)} ensembles")

        # Clean embeddings of the evaluation set; reused for CIFAR-100-C when the
        # evaluation set is the full, index-ordered test split.
        eval_is_full_test = eval_images is test_ordered
        clean_emb = clean_labels = None
        if need_custom or (need_c and eval_is_full_test):
            def encode_clean():
                return extract_image_embeddings(clipwrap, eval_images, desc="Encoding clean images")
            clean_emb, clean_labels = (cached_embeddings(clipwrap, "test", encode_clean)
                                       if eval_is_full_test else encode_clean())

        if need_custom:
            print(f"\n--- Custom corruption suite ({len(eval_images)} images) ---")
            run_suite(model_name, CUSTOM_SUITE, model_dir, classes, classifiers, probe,
                      clean_emb, clean_labels,
                      custom_conditions(clipwrap, eval_images), list(CORRUPTIONS),
                      dataset_info,
                      f"{EVAL_SPLIT} split ({len(eval_images)} images)", start_time)

        if need_c:
            print(f"\n--- CIFAR-100-C ({len(test_ordered)} test images) ---")
            if eval_is_full_test:
                test_emb, test_labels = clean_emb, clean_labels
            else:
                test_emb, test_labels = extract_image_embeddings(
                    clipwrap, test_ordered, desc="Encoding clean test images")
            c_info = dict(dataset_info, eval_split="test",
                          eval_samples_used=len(test_ordered),
                          eval_samples_per_class=None, benchmark="CIFAR-100-C")
            run_suite(model_name, C_SUITE, suite_dir(model_name, C_SUITE), classes,
                      classifiers, probe, test_emb, test_labels,
                      cifar100c_conditions(clipwrap, classes, c_names, c_labels), c_names,
                      c_info, f"test split ({len(test_ordered)} images)", start_time)
    finally:
        clipwrap.close()
        del clipwrap
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"[{model_name}] finished in {(time.time() - start_time) / 60:.1f} minutes")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main(model_names=None):
    """
    Full zero-shot robustness study.

    For every model in ``model_names`` (default: config.MODEL_NAMES):
      1. fit a linear probe on the train split,
      2. evaluate every prompt template, the prompt ensembles and the probe on
         the clean evaluation images,
      3. run the custom corruption suite and CIFAR-100-C, scoring all of them
         on identical corrupted images, with bootstrap confidence intervals,
      4. write CSVs, figures, summary JSON and significance tests to
         RESULTS_DIR/<model>/ and RESULTS_DIR/<model>/cifar100c/.
    Finally a cross-model comparison is written to RESULTS_DIR.

    Finished model/suite combinations are skipped, so an interrupted run can
    simply be started again.
    """
    model_names = list(model_names or MODEL_NAMES)
    start_total_time = time.time()
    set_seed(SEED)

    print("Starting Zero-Shot Vision-Language Robustness Study...")
    print(f"Device: {DEVICE}")
    if torch.cuda.is_available():
        torch.multiprocessing.set_start_method('spawn', force=True)
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"Models: {len(model_names)}  |  Batch size: {BATCH_SIZE}  |  Max workers: {MAX_WORKERS}")

    # 1. Dataset
    print("Setting up dataset...")
    classes = setup_cifar100()
    print(f"Dataset prepared with {len(classes)} classes")

    print("Loading datasets...")
    train_images, _ = load_images_parallel(TRAIN_DIR)
    val_images, _ = load_images_parallel(VAL_DIR)
    test_images, _ = load_images_parallel(TEST_DIR)
    print(f"Loaded: {len(train_images)} train, {len(val_images)} val, {len(test_images)} test images")

    if EVAL_SPLIT not in ("val", "test"):
        raise ValueError(f"EVAL_SPLIT must be 'val' or 'test', got {EVAL_SPLIT!r}")

    # Test images in original CIFAR-100 order (= order inside CIFAR-100-C)
    test_ordered = sort_by_file_index(test_images)
    if EVAL_SPLIT == "test" and EVAL_SAMPLES_PER_CLASS is None:
        eval_images = test_ordered
    else:
        split_images = test_images if EVAL_SPLIT == "test" else val_images
        eval_images = stratified_subset(split_images, EVAL_SAMPLES_PER_CLASS)
    n_eval_classes = len({item["class_idx"] for item in eval_images})
    print(f"Evaluation set: {EVAL_SPLIT} split, {len(eval_images)} images, "
          f"{n_eval_classes} of {len(classes)} classes")

    dataset_info = {
        "name": DATASET_NAME,
        "num_classes": len(classes),
        "train_samples": len(train_images),
        "val_samples": len(val_images),
        "test_samples": len(test_images),
        "eval_split": EVAL_SPLIT,
        "eval_samples_used": len(eval_images),
        "eval_classes_covered": n_eval_classes,
        "eval_samples_per_class": EVAL_SAMPLES_PER_CLASS,
    }

    # 2. CIFAR-100-C (downloaded automatically on first use)
    c_names, c_labels = [], None
    if RUN_CIFAR100C:
        try:
            cifar100c.ensure_cifar100c()
            c_ready = True
        except Exception as e:
            c_ready = False
            print("\n" + "!" * 70)
            print(f"CIFAR-100-C is not available:\n{e}")
            print("Continuing with the custom corruption suite only. Once the file is in\n"
                  "place, run python main.py again: finished work is skipped and only\n"
                  "CIFAR-100-C is added.")
            print("!" * 70 + "\n")
        if c_ready:
            c_names = list(cifar100c.CIFAR100C_ALL if CIFAR100C_INCLUDE_EXTRA
                           else cifar100c.CIFAR100C_MAIN)
            c_labels = cifar100c.load_labels()
            ours = np.array([item["class_idx"] for item in test_ordered])
            if len(ours) != len(c_labels) or not np.array_equal(ours, c_labels):
                raise RuntimeError(
                    "The local CIFAR-100 test images do not line up with the CIFAR-100-C "
                    "labels, so clean and corrupted images cannot be paired. Delete "
                    "cifar-100-python_processed/ and run again to rebuild the dataset.")
            print(f"CIFAR-100-C ready: {len(c_names)} corruptions x {cifar100c.N_SEVERITIES} severities, "
                  f"labels match the local test split")

    # 3. Models
    failed = []
    for model_name in model_names:
        try:
            evaluate_model(model_name, classes, train_images, val_images, eval_images, test_ordered,
                           dataset_info, c_names, c_labels)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[ERROR] {model_name} failed: {e}. Continuing with the next model.")
            failed.append(model_name)

    # 4. Cross-model comparison
    try:
        model_comparison.build(RESULTS_DIR)
    except Exception as e:
        print(f"[WARN] Model comparison failed ({e}); run python model_comparison.py later.")

    print("\n" + "=" * 70)
    print("ZERO-SHOT ROBUSTNESS STUDY COMPLETED")
    print("=" * 70)
    print(f"Total time: {(time.time() - start_total_time) / 60:.1f} minutes")
    print(f"Results:    {RESULTS_DIR}/<model>/ and {RESULTS_DIR}/<model>/{C_SUITE}/")
    print(f"Comparison: {RESULTS_DIR}/model_comparison.csv")
    if failed:
        print(f"Failed models (re-run to retry): {failed}")
    print("=" * 70)
    return failed


# -------------------
# EXECUTION
# -------------------
if __name__ == "__main__":
    main()
