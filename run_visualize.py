"""
run_visualization.py
====================
Standalone script — regenerates all plots from previously saved CSV results
WITHOUT re-running CLIP inference or any GPU code.

Usage
-----
    python run_visualization.py

Optional CLI overrides
----------------------
    python run_visualization.py --results_dir my_results --out_dir my_plots
    python run_visualization.py --clean clean.csv --robust robust.csv

Expected files (auto-detected inside --results_dir):
    clean_performance.csv   → produced by zero_shot_eval()
    robustness_results.csv  → produced by robustness_test() / progressive_corruption_testing()

Both files must exist.  The script will tell you exactly which columns it
found and which ones are missing so you can diagnose any mismatch quickly.

Notes on package layout
-----------------------
Both visualization.py and clip_probe_visualization.py must live inside a
subfolder named  `visualization/`  (with an __init__.py) so that the
cross-import inside visualization.py works:
    from visualization.clip_probe_visualization import ...

Directory structure expected:
    run_visualize.py
    visualization/
        __init__.py          ← can be empty
        visualization.py
        clip_probe_visualization.py
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np

# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Re-run visualizations from saved CSVs")
    p.add_argument("--results_dir", default="results_zero_shot_research",
                   help="Folder that contains the saved CSV files (default: results_zero_shot_research)")
    p.add_argument("--out_dir", default=None,
                   help="Where to save the new PNGs (default: same as results_dir)")
    p.add_argument("--clean",  default=None,
                   help="Explicit path to clean_performance.csv (overrides --results_dir)")
    p.add_argument("--robust", default=None,
                   help="Explicit path to robustness_results.csv (overrides --results_dir)")
    p.add_argument("--no_robust", action="store_true",
                   help="Skip robustness plots even if the file exists")
    return p.parse_args()


# ── Helpers ──────────────────────────────────────────────────────────────────

REQUIRED_CLEAN  = {"prompt", "top1", "top5"}

# CHANGED: added clean_top5 — required by save_baselines() in clip_probe_visualization.py
REQUIRED_ROBUST = {"prompt", "corruption", "severity",
                   "clean_top1", "clean_top5", "corrupted_top1", "robustness_drop_top1"}

def _check_columns(df, required, label):
    missing = required - set(df.columns)
    if missing:
        print(f"\n[ERROR] {label} is missing required columns: {missing}")
        print(f"        Columns found: {list(df.columns)}")
        sys.exit(1)
    print(f"  ✔  {label}: {len(df)} rows, columns OK")


def load_clean(path):
    df = pd.read_csv(path)
    _check_columns(df, REQUIRED_CLEAN, "clean_performance.csv")
    # Drop rows that belong to 'linear_probe' if they were accidentally stored
    df = df[df["prompt"] != "linear_probe"].reset_index(drop=True)
    # Ensure numeric columns
    df["top1"] = pd.to_numeric(df["top1"], errors="coerce")
    df["top5"] = pd.to_numeric(df["top5"], errors="coerce")
    df = df.dropna(subset=["top1", "top5"])
    # total_samples is optional — add dummy if missing so visualization doesn't break
    if "total_samples" not in df.columns:
        df["total_samples"] = 0
    return df


def load_robust(path):
    df = pd.read_csv(path)
    _check_columns(df, REQUIRED_ROBUST, "robustness_results.csv")
    for col in ("clean_top1", "clean_top5", "corrupted_top1", "robustness_drop_top1"):
        # CHANGED: also coerce clean_top5 which is needed by clip_probe_visualization.py
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["severity"] = pd.to_numeric(df["severity"], errors="coerce").astype(int)
    df = df.dropna(subset=["clean_top1", "corrupted_top1", "robustness_drop_top1"])
    return df


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── Resolve file paths ────────────────────────────────────────────────────
    results_dir = args.results_dir
    clean_path  = args.clean  or os.path.join(results_dir, "clean_performance.csv")
    robust_path = args.robust or os.path.join(results_dir, "robustness_results.csv")
    out_dir     = args.out_dir or results_dir

    os.makedirs(out_dir, exist_ok=True)

    print("=" * 60)
    print("  CLIP Zero-Shot  —  Standalone Visualization Runner")
    print("=" * 60)
    print(f"  Results dir : {results_dir}")
    print(f"  Clean CSV   : {clean_path}")
    print(f"  Robust CSV  : {robust_path}")
    print(f"  Output dir  : {out_dir}")
    print()

    # ── Load CSVs ─────────────────────────────────────────────────────────────
    if not os.path.exists(clean_path):
        print(f"[ERROR] clean_performance.csv not found at: {clean_path}")
        print("        Run the full pipeline at least once to generate it.")
        sys.exit(1)

    print("Loading CSVs …")
    df_clean = load_clean(clean_path)
    print(f"         Prompts in clean data  : {df_clean['prompt'].nunique()}")
    print(f"         Top-1 range            : {df_clean['top1'].min():.4f} – {df_clean['top1'].max():.4f}")

    df_robust = pd.DataFrame()
    if args.no_robust:
        print("  --no_robust flag set: skipping robustness plots.")
    elif not os.path.exists(robust_path):
        print(f"  [WARN] robustness_results.csv not found at: {robust_path}")
        print("         Only clean-data plots will be generated.")
    else:
        df_robust = load_robust(robust_path)
        print(f"         Prompts in robust data  : {df_robust['prompt'].nunique()}")
        print(f"         Corruptions             : {sorted(df_robust['corruption'].unique())}")
        print(f"         Severity levels         : {sorted(df_robust['severity'].unique())}")
        print(f"         Robustness drop range   : "
              f"{df_robust['robustness_drop_top1'].min():.4f} – "
              f"{df_robust['robustness_drop_top1'].max():.4f}")

        # CHANGED: report whether linear_probe rows are present.
        # visualization.py calls plot_clip_vs_probe_comparison() and
        # plot_clip_probe_slope_chart() only when linear_probe rows exist,
        # so we surface a clear warning here when they are absent.
        has_probe = "linear_probe" in df_robust["prompt"].unique()
        print(f"         linear_probe rows present : {has_probe}")
        if not has_probe:
            print("  [WARN] No linear_probe rows found in robustness_results.csv.")
            print("         CLIP vs linear probe comparison plots will be skipped.")

    print()

    # ── Import visualization package ──────────────────────────────────────────
    # CHANGED: the import path is  visualization.visualization  (not just
    # visualization) because visualization.py itself does:
    #     from visualization.clip_probe_visualization import ...
    # which requires both files to live inside a  visualization/  package
    # directory.  We insert the *parent* of that package into sys.path.
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)

    try:
        # CHANGED: correct sub-module import path to match the package layout
        # expected by visualization.py's own cross-import of clip_probe_visualization
        from visualization.visualization import run_all_visualizations
    except ImportError as e:
        print(f"[ERROR] Could not import visualization.py: {e}")
        print("        Expected layout:")
        print("            run_visualize.py")
        print("            visualization/")
        print("                __init__.py")
        print("                visualization.py")
        print("                clip_probe_visualization.py")
        print("        Make sure this structure exists, or add the parent")
        print("        directory to PYTHONPATH.")
        sys.exit(1)

    # ── Run all visualizations ────────────────────────────────────────────────
    print("Generating visualizations …")
    np.random.seed(42)

    # NOTE: run_all_visualizations() in visualization.py already handles the
    # CLIP vs probe plots internally — no need to call them separately here.
    prompt_resilience = run_all_visualizations(
        df_clean  = df_clean,
        df_robust = df_robust,
        save_dir  = out_dir,
        classes   = None,   # no confusion matrix without raw predictions
    )

    # ── Print resilience summary ──────────────────────────────────────────────
    print()
    print("=" * 60)
    print("  Prompt Resilience Summary  (lower drop = more robust)")
    print("=" * 60)
    if len(prompt_resilience) > 0:
        for rank, (prompt, drop) in enumerate(prompt_resilience.items(), start=1):
            marker = "★" if rank == 1 else "▼" if rank == len(prompt_resilience) else " "
            print(f"  {marker} #{rank:02d}  drop={drop:.4f}  {prompt}")
    else:
        print("  (no robustness data)")

    print()
    print(f"✅  All plots saved to: {out_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()






# """
# run_visualization.py
# ====================
# Standalone script — regenerates all plots from previously saved CSV results
# WITHOUT re-running CLIP inference or any GPU code.

# Usage
# -----
#     python run_visualization.py

# Optional CLI overrides
# ----------------------
#     python run_visualization.py --results_dir my_results --out_dir my_plots
#     python run_visualization.py --clean clean.csv --robust robust.csv

# Expected files (auto-detected inside --results_dir):
#     clean_performance.csv   → produced by zero_shot_eval()
#     robustness_results.csv  → produced by robustness_test() / progressive_corruption_testing()

# Both files must exist.  The script will tell you exactly which columns it
# found and which ones are missing so you can diagnose any mismatch quickly.
# """

# import os
# import sys
# import argparse
# import pandas as pd
# import numpy as np

# # ── CLI ──────────────────────────────────────────────────────────────────────

# def parse_args():
#     p = argparse.ArgumentParser(description="Re-run visualizations from saved CSVs")
#     p.add_argument("--results_dir", default="results_zero_shot_research",
#                    help="Folder that contains the saved CSV files (default: results_zero_shot_research)")
#     p.add_argument("--out_dir", default=None,
#                    help="Where to save the new PNGs (default: same as results_dir)")
#     p.add_argument("--clean",  default=None,
#                    help="Explicit path to clean_performance.csv (overrides --results_dir)")
#     p.add_argument("--robust", default=None,
#                    help="Explicit path to robustness_results.csv (overrides --results_dir)")
#     p.add_argument("--no_robust", action="store_true",
#                    help="Skip robustness plots even if the file exists")
#     return p.parse_args()


# # ── Helpers ──────────────────────────────────────────────────────────────────

# REQUIRED_CLEAN  = {"prompt", "top1", "top5"}
# REQUIRED_ROBUST = {"prompt", "corruption", "severity",
#                    "clean_top1", "corrupted_top1", "robustness_drop_top1"}

# def _check_columns(df, required, label):
#     missing = required - set(df.columns)
#     if missing:
#         print(f"\n[ERROR] {label} is missing required columns: {missing}")
#         print(f"        Columns found: {list(df.columns)}")
#         sys.exit(1)
#     print(f"  ✔  {label}: {len(df)} rows, columns OK")


# def load_clean(path):
#     df = pd.read_csv(path)
#     _check_columns(df, REQUIRED_CLEAN, "clean_performance.csv")
#     # Drop rows that belong to 'linear_probe' if they were accidentally stored
#     df = df[df["prompt"] != "linear_probe"].reset_index(drop=True)
#     # Ensure numeric columns
#     df["top1"] = pd.to_numeric(df["top1"], errors="coerce")
#     df["top5"] = pd.to_numeric(df["top5"], errors="coerce")
#     df = df.dropna(subset=["top1", "top5"])
#     # total_samples is optional — add dummy if missing so visualization doesn't break
#     if "total_samples" not in df.columns:
#         df["total_samples"] = 0
#     return df


# def load_robust(path):
#     df = pd.read_csv(path)
#     _check_columns(df, REQUIRED_ROBUST, "robustness_results.csv")
#     for col in ("clean_top1", "corrupted_top1", "robustness_drop_top1"):
#         df[col] = pd.to_numeric(df[col], errors="coerce")
#     df["severity"] = pd.to_numeric(df["severity"], errors="coerce").astype(int)
#     df = df.dropna(subset=["clean_top1", "corrupted_top1", "robustness_drop_top1"])
#     return df


# # ── Main ─────────────────────────────────────────────────────────────────────

# def main():
#     args = parse_args()

#     # ── Resolve file paths ────────────────────────────────────────────────────
#     results_dir = args.results_dir
#     clean_path  = args.clean  or os.path.join(results_dir, "clean_performance.csv")
#     robust_path = args.robust or os.path.join(results_dir, "robustness_results.csv")
#     out_dir     = args.out_dir or results_dir

#     os.makedirs(out_dir, exist_ok=True)

#     print("=" * 60)
#     print("  CLIP Zero-Shot  —  Standalone Visualization Runner")
#     print("=" * 60)
#     print(f"  Results dir : {results_dir}")
#     print(f"  Clean CSV   : {clean_path}")
#     print(f"  Robust CSV  : {robust_path}")
#     print(f"  Output dir  : {out_dir}")
#     print()

#     # ── Load CSVs ─────────────────────────────────────────────────────────────
#     if not os.path.exists(clean_path):
#         print(f"[ERROR] clean_performance.csv not found at: {clean_path}")
#         print("        Run the full pipeline at least once to generate it.")
#         sys.exit(1)

#     print("Loading CSVs …")
#     df_clean = load_clean(clean_path)
#     print(f"         Prompts in clean data  : {df_clean['prompt'].nunique()}")
#     print(f"         Top-1 range            : {df_clean['top1'].min():.4f} – {df_clean['top1'].max():.4f}")

#     df_robust = pd.DataFrame()
#     if args.no_robust:
#         print("  --no_robust flag set: skipping robustness plots.")
#     elif not os.path.exists(robust_path):
#         print(f"  [WARN] robustness_results.csv not found at: {robust_path}")
#         print("         Only clean-data plots will be generated.")
#     else:
#         df_robust = load_robust(robust_path)
#         print(f"         Prompts in robust data  : {df_robust['prompt'].nunique()}")
#         print(f"         Corruptions             : {sorted(df_robust['corruption'].unique())}")
#         print(f"         Severity levels         : {sorted(df_robust['severity'].unique())}")
#         print(f"         Robustness drop range   : "
#               f"{df_robust['robustness_drop_top1'].min():.4f} – "
#               f"{df_robust['robustness_drop_top1'].max():.4f}")

#     print()

#     # ── Import visualization (from same directory or installed) ───────────────
#     # Allows running from any working directory as long as visualization.py is
#     # in the same folder as this script OR on PYTHONPATH.
#     script_dir = os.path.dirname(os.path.abspath(__file__))
#     if script_dir not in sys.path:
#         sys.path.insert(0, script_dir)

#     try:
#         from visualization.visualization import run_all_visualizations
#     except ImportError as e:
#         print(f"[ERROR] Could not import visualization.py: {e}")
#         print("        Make sure visualization.py is in the same directory as this script,")
#         print("        or add its directory to PYTHONPATH.")
#         sys.exit(1)

#     # ── Run all visualizations ────────────────────────────────────────────────
#     print("Generating visualizations …")
#     np.random.seed(42)

#     prompt_resilience = run_all_visualizations(
#         df_clean  = df_clean,
#         df_robust = df_robust,
#         save_dir  = out_dir,
#         classes   = None,   # no confusion matrix without raw predictions
#     )

#     # ── Print resilience summary ──────────────────────────────────────────────
#     print()
#     print("=" * 60)
#     print("  Prompt Resilience Summary  (lower drop = more robust)")
#     print("=" * 60)
#     if len(prompt_resilience) > 0:
#         for rank, (prompt, drop) in enumerate(prompt_resilience.items(), start=1):
#             marker = "★" if rank == 1 else "▼" if rank == len(prompt_resilience) else " "
#             print(f"  {marker} #{rank:02d}  drop={drop:.4f}  {prompt}")
#     else:
#         print("  (no robustness data)")

#     print()
#     print(f"✅  All plots saved to: {out_dir}")
#     print("=" * 60)


# if __name__ == "__main__":
#     main()