"""
stats_tests.py
==============
Statistical significance testing on existing CSVs.
No GPU required. Run after main.py has produced results.

Outputs:
  results_zero_shot_research/stats_prompt_tests.csv
  results_zero_shot_research/stats_corruption_tests.csv
  results_zero_shot_research/stats_summary.json
"""

import os
import json
import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations

RESULTS_DIR = "results_zero_shot_research"

def cohens_d(a, b):
    pooled_std = np.sqrt((np.std(a, ddof=1)**2 + np.std(b, ddof=1)**2) / 2)
    return (np.mean(a) - np.mean(b)) / pooled_std if pooled_std > 0 else 0.0

def test_prompts(df_robust):
    """
    Pairwise Wilcoxon signed-rank test between all prompt pairs
    on robustness_drop_top1. Returns DataFrame of results.
    """
    prompts = [p for p in df_robust["prompt"].unique() if p != "linear_probe"]
    rows = []
    for p1, p2 in combinations(prompts, 2):
        a = df_robust[df_robust["prompt"] == p1]["robustness_drop_top1"].values
        b = df_robust[df_robust["prompt"] == p2]["robustness_drop_top1"].values
        # Match lengths (same corruption×severity combinations)
        min_len = min(len(a), len(b))
        a, b = a[:min_len], b[:min_len]
        if len(a) < 5:
            continue
        stat, p_val = stats.wilcoxon(a, b, alternative="two-sided")
        rows.append({
            "prompt_1": p1,
            "prompt_2": p2,
            "mean_drop_1": round(float(np.mean(a)), 6),
            "mean_drop_2": round(float(np.mean(b)), 6),
            "wilcoxon_stat": round(float(stat), 4),
            "p_value": round(float(p_val), 6),
            "significant_p05": p_val < 0.05,
            "cohens_d": round(float(cohens_d(a, b)), 4),
        })
    return pd.DataFrame(rows).sort_values("p_value")

def test_best_vs_worst(df_robust):
    """
    Focused test: best prompt vs worst prompt (by mean drop).
    Returns dict.
    """
    prompts = [p for p in df_robust["prompt"].unique() if p != "linear_probe"]
    mean_drops = {p: df_robust[df_robust["prompt"] == p]["robustness_drop_top1"].mean()
                  for p in prompts}
    best  = min(mean_drops, key=mean_drops.get)
    worst = max(mean_drops, key=mean_drops.get)

    a = df_robust[df_robust["prompt"] == best]["robustness_drop_top1"].values
    b = df_robust[df_robust["prompt"] == worst]["robustness_drop_top1"].values
    min_len = min(len(a), len(b))
    a, b = a[:min_len], b[:min_len]

    stat, p_val = stats.wilcoxon(a, b, alternative="two-sided")
    t_stat, t_p  = stats.ttest_rel(a, b)

    return {
        "best_prompt":       best,
        "worst_prompt":      worst,
        "best_mean_drop":    round(float(np.mean(a)), 6),
        "worst_mean_drop":   round(float(np.mean(b)), 6),
        "gap":               round(float(np.mean(b) - np.mean(a)), 6),
        "wilcoxon_stat":     round(float(stat), 4),
        "wilcoxon_p":        round(float(p_val), 6),
        "paired_t_stat":     round(float(t_stat), 4),
        "paired_t_p":        round(float(t_p), 6),
        "cohens_d":          round(float(cohens_d(b, a)), 4),
        "significant_p05":   bool(p_val < 0.05),
    }

def test_corruptions(df_robust):
    """
    Friedman test across corruption types (non-parametric ANOVA).
    Then pairwise Wilcoxon between corruption categories.
    """
    corruptions = [c for c in df_robust["corruption"].unique()]
    groups = [df_robust[df_robust["corruption"] == c]["robustness_drop_top1"].values
              for c in corruptions]
    min_len = min(len(g) for g in groups)
    groups_trimmed = [g[:min_len] for g in groups]

    friedman_stat, friedman_p = stats.friedmanchisquare(*groups_trimmed)

    rows = []
    for c1, c2 in combinations(corruptions, 2):
        a = df_robust[df_robust["corruption"] == c1]["robustness_drop_top1"].values
        b = df_robust[df_robust["corruption"] == c2]["robustness_drop_top1"].values
        min_len = min(len(a), len(b))
        a, b = a[:min_len], b[:min_len]
        if len(a) < 3:
            continue
        stat, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")
        rows.append({
            "corruption_1": c1,
            "corruption_2": c2,
            "mean_drop_1":  round(float(np.mean(a)), 6),
            "mean_drop_2":  round(float(np.mean(b)), 6),
            "mannwhitney_stat": round(float(stat), 4),
            "p_value":      round(float(p_val), 6),
            "significant_p05": p_val < 0.05,
        })

    return pd.DataFrame(rows).sort_values("p_value"), {
        "friedman_stat": round(float(friedman_stat), 4),
        "friedman_p":    round(float(friedman_p), 6),
        "significant_p05": bool(friedman_p < 0.05),
    }

def main():
    robust_path = os.path.join(RESULTS_DIR, "robustness_results.csv")
    if not os.path.exists(robust_path):
        print(f"ERROR: {robust_path} not found. Run main.py first.")
        return

    df = pd.read_csv(robust_path)
    for col in ("robustness_drop_top1", "clean_top1", "corrupted_top1"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["robustness_drop_top1"])

    print("Running prompt pairwise tests...")
    df_prompt_tests = test_prompts(df)
    df_prompt_tests.to_csv(
        os.path.join(RESULTS_DIR, "stats_prompt_tests.csv"), index=False)
    print(f"  {len(df_prompt_tests)} prompt pairs tested.")

    print("Running best vs worst prompt test...")
    bvw = test_best_vs_worst(df)
    print(f"  Best: {bvw['best_prompt'][:40]}  drop={bvw['best_mean_drop']}")
    print(f"  Worst: {bvw['worst_prompt'][:40]}  drop={bvw['worst_mean_drop']}")
    print(f"  Wilcoxon p={bvw['wilcoxon_p']}  Cohen's d={bvw['cohens_d']}")

    print("Running corruption Friedman + pairwise tests...")
    df_corr_tests, friedman = test_corruptions(df)
    df_corr_tests.to_csv(
        os.path.join(RESULTS_DIR, "stats_corruption_tests.csv"), index=False)
    print(f"  Friedman p={friedman['friedman_p']}")

    summary = {
        "best_vs_worst_prompt": bvw,
        "friedman_corruption":  friedman,
        "n_significant_prompt_pairs": int(df_prompt_tests["significant_p05"].sum()),
        "n_total_prompt_pairs":       len(df_prompt_tests),
        "n_significant_corruption_pairs": int(df_corr_tests["significant_p05"].sum()),
        "n_total_corruption_pairs":       len(df_corr_tests),
    }
    with open(os.path.join(RESULTS_DIR, "stats_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone. Results in {RESULTS_DIR}/stats_*.csv and stats_summary.json")

if __name__ == "__main__":
    main()