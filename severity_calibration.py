"""
severity_calibration.py
=======================
Computes PSNR and SSIM for each corruption × severity combination
on a small random sample of validation images.
Validates that severity scale is monotone and documents it for the paper.
Prints a warning for any corruption whose PSNR does not fall as severity rises.

Outputs:
  results_zero_shot_research/severity_calibration.csv
  results_zero_shot_research/severity_calibration.png

Run after data_setup.py has populated the val directory.
No GPU required.
"""

import os
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from config import CORRUPTIONS, SEVERITY_LEVELS, VAL_DIR, RESULTS_DIR, SEED
from data_loader import build_corruption

N_SAMPLES = 100   # images to average over; 100 is fast and stable
PSNR_CAP  = 60.0  # dB, used when a corruption leaves an image (almost) unchanged


def compute_metrics(clean, corrupted):
    # Identical images give infinite PSNR; cap it so the mean stays finite
    if np.array_equal(clean, corrupted):
        p = PSNR_CAP
    else:
        p = min(psnr(clean, corrupted, data_range=255), PSNR_CAP)
    s = ssim(clean, corrupted, channel_axis=2, data_range=255)
    return p, s


def main():
    print(f"Loading {N_SAMPLES} sample images from {VAL_DIR}...")

    # Walk val dir directly (flat glob)
    paths = []
    for root, dirs, files in os.walk(VAL_DIR):
        for fname in files:
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                paths.append(os.path.join(root, fname))
    paths.sort()                       # os.walk order is filesystem dependent
    random.Random(SEED).shuffle(paths)
    paths = paths[:N_SAMPLES]

    images = []
    for p in paths:
        try:
            images.append(np.array(Image.open(p).convert("RGB")))
        except Exception:
            continue
    print(f"  Loaded {len(images)} images.")

    rows = []
    for corruption_name in CORRUPTIONS:
        for severity in SEVERITY_LEVELS:
            # Same seeded transform the evaluation pipeline uses
            corruption_fn = build_corruption(corruption_name, severity)
            psnr_vals, ssim_vals = [], []
            for img in images:
                try:
                    result = corruption_fn(image=img)
                    corrupted = result["image"]
                    p_val, s_val = compute_metrics(img, corrupted)
                    psnr_vals.append(p_val)
                    ssim_vals.append(s_val)
                except Exception as e:
                    continue
            if psnr_vals:
                rows.append({
                    "corruption":   corruption_name,
                    "severity":     severity,
                    "mean_psnr":    round(float(np.mean(psnr_vals)), 3),
                    "std_psnr":     round(float(np.std(psnr_vals)),  3),
                    "mean_ssim":    round(float(np.mean(ssim_vals)), 4),
                    "std_ssim":     round(float(np.std(ssim_vals)),  4),
                    "n_images":     len(psnr_vals),
                })
                print(f"  {corruption_name} sev{severity}: "
                      f"PSNR={np.mean(psnr_vals):.2f}  SSIM={np.mean(ssim_vals):.4f}")

    df = pd.DataFrame(rows)

    # Monotonicity check: PSNR should fall as severity rises
    for corruption, sub in df.groupby("corruption"):
        vals = sub.sort_values("severity")["mean_psnr"].values
        if not np.all(np.diff(vals) < 0):
            print(f"  [WARN] {corruption}: PSNR is not strictly decreasing with severity {list(vals)}")

    out_csv = os.path.join(RESULTS_DIR, "severity_calibration.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")

    # Plot: PSNR and SSIM vs severity per corruption
    corruptions = df["corruption"].unique()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#FAFBFD")
    for corruption in corruptions:
        sub = df[df["corruption"] == corruption].sort_values("severity")
        axes[0].plot(sub["severity"], sub["mean_psnr"],
                     marker="o", label=corruption.replace("_", " ").title())
        axes[1].plot(sub["severity"], sub["mean_ssim"],
                     marker="o", label=corruption.replace("_", " ").title())

    for ax, metric in zip(axes, ["Mean PSNR (dB)", "Mean SSIM"]):
        ax.set_xlabel("Severity Level", fontsize=11)
        ax.set_ylabel(metric, fontsize=11)
        ax.legend(fontsize=7.5, ncol=2)
        ax.grid(color="#E4E8F0", linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_title("PSNR vs Severity (lower = more corrupted)", fontweight="bold")
    axes[1].set_title("SSIM vs Severity (lower = more corrupted)", fontweight="bold")
    fig.suptitle("Severity Calibration — Albumentations Corruption Suite",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out_png = os.path.join(RESULTS_DIR, "severity_calibration.png")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()