"""
stats_tests.py
==============
Statistical significance testing on existing CSVs.
No GPU required. Run after main.py has produced results.

All tests are paired, because every prompt (and the linear probe) is evaluated
on the same corrupted images for each corruption x severity condition:

  Prompts      - pairwise Wilcoxon signed-rank across the corruption x severity
                 conditions, Holm-corrected over all prompt pairs.
  Corruptions  - Friedman test with (prompt, severity) as blocks, followed by
                 pairwise Wilcoxon signed-rank, Holm-corrected.
  CLIP vs probe- Wilcoxon signed-rank on per-condition drops (mean CLIP prompt
                 vs linear probe).

Linear-probe rows are excluded from the prompt and corruption tests.

"Prompts" here are the single templates and the prompt ensembles.

By default every results folder is processed (one per model, plus its
cifar100c/ sub-folder); main.py also runs these tests automatically.

    python stats_tests.py
    python stats_tests.py --results_dir results_zero_shot_research/<model>/cifar100c

Outputs (inside each results folder):
  stats_prompt_tests.csv
  stats_corruption_tests.csv
  stats_summary.json
"""

import os
import json
import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations

RESULTS_DIR = "results_zero_shot_research"
PROBE = "linear_probe"
METRIC = "robustness_drop_top1"


def cohens_d(a, b):
    """Cohen's d with pooled SD (treats the two samples as independent)."""
    pooled_std = np.sqrt((np.std(a, ddof=1)**2 + np.std(b, ddof=1)**2) / 2)
    return (np.mean(a) - np.mean(b)) / pooled_std if pooled_std > 0 else 0.0


def cohens_dz(a, b):
    """Paired effect size: mean of the differences / SD of the differences."""
    diff = np.asarray(a) - np.asarray(b)
    sd = np.std(diff, ddof=1)
    return float(np.mean(diff) / sd) if sd > 0 else 0.0


def holm_adjust(p_values):
    """Holm-Bonferroni adjusted p-values (controls family-wise error rate)."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running_max)
    return adjusted


def paired_wilcoxon(a, b):
    """Wilcoxon signed-rank test; returns (stat, p). Identical samples give p=1."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if np.allclose(a, b):
        return 0.0, 1.0
    stat, p_val = stats.wilcoxon(a, b, alternative="two-sided")
    return float(stat), float(p_val)


def _clip_only(df_robust):
    return df_robust[df_robust["prompt"] != PROBE]


def _prompt_matrix(df_robust):
    """Rows = corruption x severity conditions, columns = prompts (aligned)."""
    return (_clip_only(df_robust)
            .pivot_table(index=["corruption", "severity"], columns="prompt",
                         values=METRIC, aggfunc="mean")
            .dropna())


def _corruption_matrix(df_robust):
    """Rows = prompt x severity blocks, columns = corruptions (aligned)."""
    return (_clip_only(df_robust)
            .pivot_table(index=["prompt", "severity"], columns="corruption",
                         values=METRIC, aggfunc="mean")
            .dropna())


def test_prompts(df_robust):
    """
    Pairwise Wilcoxon signed-rank test between all prompt pairs on
    robustness_drop_top1, paired by corruption x severity condition.
    """
    mat = _prompt_matrix(df_robust)
    rows = []
    if len(mat) < 5:
        return pd.DataFrame(rows)
    for p1, p2 in combinations(mat.columns, 2):
        a, b = mat[p1].values, mat[p2].values
        stat, p_val = paired_wilcoxon(a, b)
        rows.append({
            "prompt_1": p1,
            "prompt_2": p2,
            "mean_drop_1": round(float(np.mean(a)), 6),
            "mean_drop_2": round(float(np.mean(b)), 6),
            "n_conditions": len(a),
            "wilcoxon_stat": round(stat, 4),
            "p_value": round(p_val, 6),
            "cohens_d": round(float(cohens_d(a, b)), 4),
            "cohens_dz": round(cohens_dz(a, b), 4),
            "_p_raw": p_val,
        })
    df = pd.DataFrame(rows)
    df["p_holm"] = holm_adjust(df["_p_raw"].values).round(6)
    df["significant_p05"] = df["_p_raw"] < 0.05
    df["significant_holm_p05"] = holm_adjust(df["_p_raw"].values) < 0.05
    return df.drop(columns="_p_raw").sort_values("p_value").reset_index(drop=True)


def test_best_vs_worst(df_robust):
    """Focused paired test: best prompt vs worst prompt (by mean drop)."""
    mat = _prompt_matrix(df_robust)
    means = mat.mean()
    best, worst = means.idxmin(), means.idxmax()
    a, b = mat[best].values, mat[worst].values

    stat, p_val = paired_wilcoxon(a, b)
    t_stat, t_p = stats.ttest_rel(a, b)

    return {
        "best_prompt":       best,
        "worst_prompt":      worst,
        "best_mean_drop":    round(float(np.mean(a)), 6),
        "worst_mean_drop":   round(float(np.mean(b)), 6),
        "gap":               round(float(np.mean(b) - np.mean(a)), 6),
        "n_conditions":      int(len(a)),
        "wilcoxon_stat":     round(stat, 4),
        "wilcoxon_p":        round(p_val, 6),
        "paired_t_stat":     round(float(t_stat), 4),
        "paired_t_p":        round(float(t_p), 6),
        "cohens_d":          round(float(cohens_d(b, a)), 4),
        "cohens_dz":         round(cohens_dz(b, a), 4),
        "significant_p05":   bool(p_val < 0.05),
        "note": "Selected post hoc as the extreme pair; see p_holm in "
                "stats_prompt_tests.csv for the multiplicity-corrected value.",
    }


def test_corruptions(df_robust):
    """
    Friedman test across corruption types with (prompt, severity) blocks,
    then pairwise Wilcoxon signed-rank tests, Holm-corrected.
    """
    mat = _corruption_matrix(df_robust)
    corruptions = list(mat.columns)

    friedman_stat, friedman_p = stats.friedmanchisquare(
        *[mat[c].values for c in corruptions])

    rows = []
    for c1, c2 in combinations(corruptions, 2):
        a, b = mat[c1].values, mat[c2].values
        stat, p_val = paired_wilcoxon(a, b)
        rows.append({
            "corruption_1": c1,
            "corruption_2": c2,
            "mean_drop_1":  round(float(np.mean(a)), 6),
            "mean_drop_2":  round(float(np.mean(b)), 6),
            "n_blocks":     len(a),
            "wilcoxon_stat": round(stat, 4),
            "p_value":      round(p_val, 6),
            "cohens_dz":    round(cohens_dz(a, b), 4),
            "_p_raw":       p_val,
        })
    df = pd.DataFrame(rows)
    df["p_holm"] = holm_adjust(df["_p_raw"].values).round(6)
    df["significant_p05"] = df["_p_raw"] < 0.05
    df["significant_holm_p05"] = holm_adjust(df["_p_raw"].values) < 0.05
    df = df.drop(columns="_p_raw").sort_values("p_value").reset_index(drop=True)

    return df, {
        "friedman_stat": round(float(friedman_stat), 4),
        "friedman_p":    round(float(friedman_p), 6),
        "n_blocks":      int(len(mat)),
        "n_corruptions": len(corruptions),
        "significant_p05": bool(friedman_p < 0.05),
    }


def test_clip_vs_probe(df_robust):
    """
    Paired comparison of robustness drop: mean over CLIP prompts vs the linear
    probe, across corruption x severity conditions. Returns None if the probe
    is absent.
    """
    probe = df_robust[df_robust["prompt"] == PROBE]
    if probe.empty:
        return None
    clip_mean = _clip_only(df_robust).groupby(["corruption", "severity"])[METRIC].mean()
    probe_drop = probe.groupby(["corruption", "severity"])[METRIC].mean()
    both = pd.concat([clip_mean.rename("clip"), probe_drop.rename("probe")], axis=1).dropna()
    stat, p_val = paired_wilcoxon(both["clip"].values, both["probe"].values)
    return {
        "clip_mean_drop":  round(float(both["clip"].mean()), 6),
        "probe_mean_drop": round(float(both["probe"].mean()), 6),
        "n_conditions":    int(len(both)),
        "wilcoxon_stat":   round(stat, 4),
        "wilcoxon_p":      round(p_val, 6),
        "cohens_dz":       round(cohens_dz(both["clip"].values, both["probe"].values), 4),
        "significant_p05": bool(p_val < 0.05),
    }


def run(results_dir=RESULTS_DIR):
    """Run every test on one results folder and write its stats_* files there."""
    robust_path = os.path.join(results_dir, "robustness_results.csv")
    if not os.path.exists(robust_path):
        print(f"ERROR: {robust_path} not found. Run main.py first.")
        return None

    df = pd.read_csv(robust_path)
    for col in (METRIC, "clean_top1", "corrupted_top1"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=[METRIC])

    print(f"Statistical tests for {results_dir}")
    df_prompt_tests = test_prompts(df)
    df_prompt_tests.to_csv(
        os.path.join(results_dir, "stats_prompt_tests.csv"), index=False)
    print(f"  {len(df_prompt_tests)} prompt pairs tested.")

    bvw = test_best_vs_worst(df)
    print(f"  Best: {bvw['best_prompt'][:40]}  drop={bvw['best_mean_drop']}")
    print(f"  Worst: {bvw['worst_prompt'][:40]}  drop={bvw['worst_mean_drop']}")
    print(f"  Wilcoxon p={bvw['wilcoxon_p']}  Cohen's dz={bvw['cohens_dz']}")

    df_corr_tests, friedman = test_corruptions(df)
    df_corr_tests.to_csv(
        os.path.join(results_dir, "stats_corruption_tests.csv"), index=False)
    print(f"  Friedman p={friedman['friedman_p']}")

    clip_vs_probe = test_clip_vs_probe(df)
    if clip_vs_probe:
        print(f"  CLIP vs probe: Wilcoxon p={clip_vs_probe['wilcoxon_p']}")

    summary = {
        "best_vs_worst_prompt": bvw,
        "friedman_corruption":  friedman,
        "clip_vs_linear_probe": clip_vs_probe,
        "n_total_prompt_pairs":       len(df_prompt_tests),
        "n_significant_prompt_pairs": int(df_prompt_tests["significant_p05"].sum()),
        "n_significant_prompt_pairs_holm": int(df_prompt_tests["significant_holm_p05"].sum()),
        "n_total_corruption_pairs":       len(df_corr_tests),
        "n_significant_corruption_pairs": int(df_corr_tests["significant_p05"].sum()),
        "n_significant_corruption_pairs_holm": int(df_corr_tests["significant_holm_p05"].sum()),
    }
    with open(os.path.join(results_dir, "stats_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def find_result_dirs(root=RESULTS_DIR):
    """Every folder under ``root`` (inclusive) that holds a robustness_results.csv."""
    found = []
    for current, _dirs, files in os.walk(root):
        if "robustness_results.csv" in files:
            found.append(current)
    return sorted(found)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Significance tests on saved results")
    parser.add_argument("--results_dir", default=None,
                        help="One results folder. Default: every folder under "
                             f"{RESULTS_DIR}/ that contains robustness_results.csv")
    args = parser.parse_args()

    dirs = [args.results_dir] if args.results_dir else find_result_dirs()
    if not dirs:
        print(f"ERROR: no robustness_results.csv found under {RESULTS_DIR}. Run main.py first.")
        return
    for d in dirs:
        run(d)
    print(f"\nDone. stats_*.csv and stats_summary.json written to {len(dirs)} folder(s).")


if __name__ == "__main__":
    main()
