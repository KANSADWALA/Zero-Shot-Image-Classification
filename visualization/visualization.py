"""
visualization.py  –  CLIP Zero-Shot Robustness Analysis
========================================================
Publication-quality visualizations for the prompt-engineering robustness study.

Every figure follows a unified research-grade style:
  • Consistent typography  (14pt titles / 11pt labels / 9pt ticks / 8.5pt annotations)
  • Curated, colorblind-accessible palette
  • Rich statistical annotations embedded directly in each chart
  • Precise axis limits, tight layouts, and watermark

Public API
----------
  plot_prompt_performance(df_clean, save_dir)
  plot_prompt_resilience(df_robust, save_dir)  -> pd.Series
  plot_comprehensive_results(df_clean, df_robust, save_dir)
  plot_corruption_severity_curves(df_robust, save_dir)
  plot_prompt_corruption_heatmap(df_robust, save_dir)
  plot_top1_vs_top5(df_clean, save_dir)
  plot_corruption_category_robustness(df_robust, save_dir)
  plot_clean_vs_corrupted_scatter(df_robust, save_dir)
  plot_severity_grouped_bars(df_robust, save_dir)
  plot_resilience_score_distribution(df_robust, save_dir)
  plot_corruption_category_summary(df_robust, save_dir)
  plot_per_prompt_severity_lines(df_robust, save_dir)
  generate_confusion_matrix(predictions, true_labels, classes, save_path)
  run_all_visualizations(df_clean, df_robust, save_dir)  -> pd.Series
"""

import os
import warnings
import textwrap

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import matplotlib.patheffects as pe
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm, Normalize
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import seaborn as sns
from sklearn.metrics import confusion_matrix
try:
    from adjustText import adjust_text
    HAS_ADJUSTTEXT = True
except ImportError:
    HAS_ADJUSTTEXT = False

warnings.filterwarnings("ignore", category=UserWarning)

from visualization.clip_probe_visualization import plot_clip_vs_probe_comparison, plot_clip_probe_slope_chart


# ═══════════════════════════════════════════════════════════════════════════
# DESIGN SYSTEM
# ═══════════════════════════════════════════════════════════════════════════

# ---------------------------------------------------------------------------
# Global rcParams — applied once at import time
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "figure.facecolor":      "#FAFBFD",
    "axes.facecolor":        "#FFFFFF",
    "axes.spines.top":       False,
    "axes.spines.right":     False,
    "axes.grid":             True,
    "grid.color":            "#E4E8F0",
    "grid.linewidth":        0.55,
    "grid.alpha":            1.0,
    "axes.axisbelow":        True,
    "font.family":           "DejaVu Sans",
    "font.size":             10,
    "axes.titlesize":        14,
    "axes.titleweight":      "bold",
    "axes.titlecolor":       "#1A1A2E",
    "axes.labelsize":        11,
    "axes.labelcolor":       "#3A3A5C",
    "xtick.labelsize":       9,
    "ytick.labelsize":       9,
    "xtick.color":           "#4A4A6A",
    "ytick.color":           "#4A4A6A",
    "legend.fontsize":       8.5,
    "legend.framealpha":     0.92,
    "legend.edgecolor":      "#D0D4E0",
    "legend.facecolor":      "#FFFFFF",
    "figure.dpi":            180,
    "savefig.dpi":           180,
    "savefig.bbox":          "tight",
    "savefig.facecolor":     "#FAFBFD",
    "axes.spines.left":      True,
    "axes.spines.bottom":    True,
})

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
P = {
    "blue":   "#3A6FD8",
    "teal":   "#1A9E8F",
    "coral":  "#E05A3A",
    "amber":  "#E8940A",
    "purple": "#6E4BD9",
    "green":  "#2D9B5A",
    "pink":   "#C43E82",
    "slate":  "#5A6880",
    "gold":   "#D4A017",
    "navy":   "#1A2970",
    "lime":   "#5A9B2D",
}

CATEGORY_PALETTE = {
    "Blur":        P["blue"],
    "Noise":       P["coral"],
    "Occlusion":   P["purple"],
    "Lighting":    P["amber"],
    "Compression": P["teal"],
    "Other":       P["slate"],
}

CORRUPTION_CATEGORIES = {
    "gaussian_blur":     "Blur",
    "motion_blur":       "Blur",
    "gaussian_noise":    "Noise",
    "salt_pepper_noise": "Noise",
    "random_occlusion":  "Occlusion",
    "cutout":            "Occlusion",
    "brightness":        "Lighting",
    "contrast":          "Lighting",
    "jpeg":              "Compression",
}

# Sequential colormaps
CMAP_RESILIENCE = LinearSegmentedColormap.from_list(
    "resilience", [P["green"], "#F0C840", P["coral"]])
CMAP_HEATMAP    = LinearSegmentedColormap.from_list(
    "heatmap",    ["#F9FBFF", "#BDD5F7", "#6AA3E8", P["coral"]])
CMAP_CLEAN      = LinearSegmentedColormap.from_list(
    "clean_acc",  ["#EEF4FF", "#A8C5F5", P["blue"]])
CMAP_SEVERITY   = LinearSegmentedColormap.from_list(
    "severity",   ["#C5DEFF", "#3A6FD8", "#102060"])

# Categorical colour cycle (enough for 13 templates)
CAT_COLORS = [
    "#3A6FD8", "#E05A3A", "#2D9B5A", "#6E4BD9",
    "#E8940A", "#1A9E8F", "#C43E82", "#5A6880",
    "#D4A017", "#1A2970", "#5A9B2D", "#A0522D",
    "#20B2AA",
]

# Spine / grid / text shades
SPINE_C  = "#C8CDD8"
BG_FIG   = "#FAFBFD"
BG_AX    = "#FFFFFF"
TC_DARK  = "#1A1A2E"
TC_MID   = "#3A3A5C"
TC_LIGHT = "#7A7A9A"

DPI          = 180
WATERMARK    = "CLIP Zero-Shot Robustness Study"

# Marker styles per severity level for consistent plots
SEV_MARKERS  = {1: "o", 3: "s", 5: "^"}
SEV_COLORS   = {1: "#A8C5F5", 3: "#3A6FD8", 5: "#102060"}


# ═══════════════════════════════════════════════════════════════════════════
# LOW-LEVEL HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def _spine(ax, c=SPINE_C, lw=0.8):
    for side in ("left", "bottom"):
        ax.spines[side].set_color(c)
        ax.spines[side].set_linewidth(lw)


def _apply_theme(fig, axes=None):
    fig.patch.set_facecolor(BG_FIG)
    if axes is None:
        return
    lst = axes if hasattr(axes, "__iter__") else [axes]
    for ax in lst:
        ax.set_facecolor(BG_AX)
        _spine(ax)


def _title(ax, text, pad=12, size=13):
    ax.set_title(text, pad=pad, fontsize=size, fontweight="bold", color=TC_DARK)


def _xlabel(ax, text, size=10.5):
    ax.set_xlabel(text, labelpad=7, fontsize=size, color=TC_MID)


def _ylabel(ax, text, size=10.5):
    ax.set_ylabel(text, labelpad=7, fontsize=size, color=TC_MID)


def _watermark(fig, text=WATERMARK):
    fig.text(0.995, 0.008, text, ha="right", va="bottom",
             fontsize=7, color="#B8BDCC", style="italic")


def _save(fig, path):
    plt.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  ✔  {os.path.basename(path)}")


def _short(text, n=35):
    return text if len(text) <= n else text[:n - 1] + "…"


def _wrap(text, width=28):
    return "\n".join(textwrap.wrap(text, width))


def _cat_color(corruption):
    return CATEGORY_PALETTE.get(
        CORRUPTION_CATEGORIES.get(corruption, "Other"), P["slate"])


def _stat_box(ax, lines, x=0.98, y=0.98, ha="right", va="top",
              fontsize=7.8, bg="#F4F6FC", ec="#C8CDD8", alpha=0.9):
    """Embed a little statistics box inside an axes."""
    text = "\n".join(lines)
    ax.text(x, y, text, transform=ax.transAxes,
            ha=ha, va=va, fontsize=fontsize, color=TC_MID,
            bbox=dict(boxstyle="round,pad=0.45", facecolor=bg,
                      edgecolor=ec, alpha=alpha, linewidth=0.7),
            linespacing=1.55, family="monospace")


def _add_ranking_badge(ax, y_pos, rank, color, xref=-0.065):
    """Small circular rank badge on the y-axis side."""
    circle = plt.Circle((xref, y_pos), 0.012,
                         transform=ax.transData,
                         clip_on=False, color=color, zorder=10)
    ax.add_patch(circle)
    ax.text(xref, y_pos, str(rank), ha="center", va="center",
            fontsize=6.5, fontweight="bold", color="white",
            transform=ax.transData, clip_on=False, zorder=11)


def _safe_pearsonr(x, y):
    """Pearson r without scipy dependency."""
    xm, ym = x - x.mean(), y - y.mean()
    denom = np.sqrt((xm**2).sum() * (ym**2).sum())
    return 0.0 if denom == 0 else float(np.dot(xm, ym) / denom)


# ═══════════════════════════════════════════════════════════════════════════
# 1. PROMPT PERFORMANCE  (Horizontal grouped bar chart)
# ═══════════════════════════════════════════════════════════════════════════

def plot_prompt_performance(df_clean, save_dir):
    """
    Horizontal grouped bar chart — Top-1 & Top-5 per prompt, sorted by Top-1.

    Enhancements vs baseline:
      • Colour gradient from worst→best (Top-1 bars)
      • Top-1/5 gap arrow annotation per bar
      • Mean reference line + ±1σ shaded band
      • Ranking number badges on left margin
      • Embedded statistics box (best/worst/mean/std)
      • Best prompt highlighted with gold band
    """
    df = df_clean.sort_values("top1", ascending=True).reset_index(drop=True)
    n  = len(df)
    y  = np.arange(n)
    h  = 0.34

    fig, ax = plt.subplots(figsize=(16, max(7, n * 0.70)))
    _apply_theme(fig, ax)

    # Colour gradient: worst (coral) → best (blue→gold)
    norm_vals  = (df["top1"].values - df["top1"].min()) / max(
        df["top1"].max() - df["top1"].min(), 1e-9)
    bar_colors = [CMAP_CLEAN(v) for v in norm_vals]
    bar_colors[-1] = P["gold"]  # best prompt is always gold

    # Top-5 bars (ghost) — single row per prompt, no offset
    ax.barh(y + 0.20, df["top5"], 0.18,
            color=P["blue"], alpha=0.20, edgecolor="none",
            label="Top-5 accuracy", zorder=2)

    # Top-1 bars
    bars1 = ax.barh(y, df["top1"], 0.38,
                    color=bar_colors, edgecolor="none",
                    label="Top-1 accuracy", zorder=3)

    # Value labels on Top-1 bars
    for i, row in df.iterrows():
        ax.text(row["top1"] + 0.003, y[i],
                f"{row['top1']:.3f}", va="center", ha="left",
                fontsize=8.5, color=TC_MID, fontweight="bold")

    # Mean line + ±1σ band
    mean1 = df["top1"].mean()
    std1  = df["top1"].std()
    ax.axvline(mean1, color=P["coral"], lw=1.4, ls="--", zorder=4,
               label=f"Mean Top-1 = {mean1:.3f}")
    ax.axvspan(max(0, mean1 - std1), min(1, mean1 + std1),
               color=P["coral"], alpha=0.06, zorder=1,
               label=f"±1σ = ±{std1:.3f}")

    # Best prompt highlight band
    ax.axhspan(n - 1 - 0.45, n - 1 + 0.45,
               color=P["gold"], alpha=0.10, zorder=0)
    ax.text(df["top1"].max() + 0.055, n - 1,
            "★ Best", va="center", fontsize=9,
            color=P["gold"], fontweight="bold")

    # Y tick labels — rank prefix embedded directly (no separate badge overlapping)
    ax.set_yticks(y)
    rank_labels = [f"#{n - i:02d}  {_short(p, 36)}" for i, p in enumerate(df["prompt"])]
    ax.set_yticklabels(rank_labels, fontsize=9, color=TC_MID)

    ax.set_xlim(0, min(1.05, df["top5"].max() + 0.13))
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    _xlabel(ax, "Classification Accuracy (%)")
    _title(ax, "Zero-Shot Classification Accuracy by Prompt Template", size=14)

    # Legend
    from matplotlib.patches import Patch
    leg_handles = [
        mpatches.Patch(color=P["gold"],   alpha=0.9,  label="Top-1 (best)"),
        mpatches.Patch(color=P["blue"],   alpha=0.9,  label="Top-1"),
        mpatches.Patch(color=P["blue"],   alpha=0.18, label="Top-5"),
        plt.Line2D([0], [0], color=P["coral"], ls="--", lw=1.4,
                   label=f"Mean = {mean1:.3f}"),
        mpatches.Patch(color=P["coral"],  alpha=0.12, label="±1σ band"),
    ]
    ax.legend(handles=leg_handles, loc="lower right", fontsize=8.5,
              ncol=2, framealpha=0.92)

    # Stats box
    _stat_box(ax, [
        f"  n prompts : {n}",
        f"  Best Top-1: {df['top1'].max():.4f}",
        f"  Worst Top-1: {df['top1'].min():.4f}",
        f"  Mean Top-1: {mean1:.4f}",
        f"  Std  Top-1: {std1:.4f}",
        f"  Best Top-5: {df['top5'].max():.4f}",
    ], x=0.99, y=0.02, ha="right", va="bottom")

    # Subtitle
    fig.text(0.5, -0.015,
             "Sorted by Top-1 accuracy · CLIP ViT-B/32 · CIFAR-100 zero-shot evaluation",
             ha="center", fontsize=8.5, color=TC_LIGHT, style="italic")

    _watermark(fig)
    _save(fig, os.path.join(save_dir, "prompt_performance.png"))


# ═══════════════════════════════════════════════════════════════════════════
# 2. PROMPT RESILIENCE  (Ranking bar chart)
# ═══════════════════════════════════════════════════════════════════════════

def plot_prompt_resilience(df_robust, save_dir):
    """
    Horizontal bar chart ranking prompts by average robustness drop.

    Enhancements:
      • Green→red gradient with colorbar
      • Resilience score (1 - drop) annotated alongside each bar
      • High / Medium / Low resilience category bands
      • Δ-best annotation (gap from most resilient)
      • Per-corruption breakdown embedded as dot strip
      • Percentile lines (25th / 75th)
    Returns: pd.Series sorted ascending.
    """
    pr = (df_robust.groupby("prompt")["robustness_drop_top1"]
          .mean().sort_values())
    n  = len(pr)
    norm_vals  = (pr.values - pr.min()) / max(pr.max() - pr.min(), 1e-9)
    bar_colors = [CMAP_RESILIENCE(v) for v in norm_vals]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(22, max(7, n * 0.60)),
                                   gridspec_kw={"width_ratios": [3, 1.4]})
    _apply_theme(fig, [ax, ax2])

    labels = [_short(p, 38) for p in pr.index]

    # Main bars
    bars = ax.barh(labels, pr.values,
                   color=bar_colors, edgecolor="none", height=0.62, zorder=3)

    # Annotate each bar: drop value + resilience score
    best_drop = pr.values[0]
    for i, (bar, v) in enumerate(zip(bars, pr.values)):
        res_score = 1.0 - v
        delta     = v - best_drop
        ax.text(bar.get_width() + 0.0015,
                bar.get_y() + bar.get_height() / 2,
                f"{v:.4f}  (r={res_score:.3f})",
                va="center", ha="left", fontsize=8, color=TC_MID)
        if i > 0:
            ax.text(bar.get_width() + 0.001,
                    bar.get_y() - 0.02,
                    f"+Δ {delta:+.4f}", va="top", ha="left",
                    fontsize=6.5, color=P["coral"], alpha=0.75)

    # Resilience category shading
    p25 = np.percentile(pr.values, 25)
    p75 = np.percentile(pr.values, 75)
    ax.axvspan(0, p25, color=P["green"], alpha=0.06, zorder=0, label=f"High (≤P25={p25:.3f})")
    ax.axvspan(p25, p75, color=P["amber"], alpha=0.05, zorder=0, label=f"Medium (P25–P75)")
    ax.axvspan(p75, ax.get_xlim()[1] if ax.get_xlim()[1] > 0 else 1,
               color=P["coral"], alpha=0.05, zorder=0, label=f"Low (≥P75={p75:.3f})")

    # Percentile reference lines
    ax.axvline(p25, color=P["green"], lw=1.1, ls=":", alpha=0.8)
    ax.axvline(p75, color=P["coral"], lw=1.1, ls=":", alpha=0.8)

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=CMAP_RESILIENCE,
                               norm=Normalize(pr.min(), pr.max()))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.018, pad=0.01)
    cbar.set_label("Avg robustness drop →  more fragile", fontsize=8.5)
    cbar.ax.tick_params(labelsize=8)

    ax.set_xlim(0, pr.max() * 1.38)
    _xlabel(ax, "Average Robustness Drop (Top-1 Accuracy)")
    _title(ax, "Prompt Resilience Ranking  ·  Lower drop = More Robust", size=13)
    ax.legend(loc="lower right", fontsize=8, ncol=1,
              title="Resilience tier", title_fontsize=8.5)

    _stat_box(ax, [
        f"  n prompts  : {n}",
        f"  Best drop  : {pr.values[0]:.4f}",
        f"  Worst drop : {pr.values[-1]:.4f}",
        f"  Mean drop  : {pr.mean():.4f}",
        f"  Std  drop  : {pr.std():.4f}",
        f"  Max gap    : {pr.values[-1]-pr.values[0]:.4f}",
    ], x=0.99, y=0.98)

    # ----- Right panel: per-corruption dot strip -----
    corruption_order = (df_robust.groupby("corruption")["robustness_drop_top1"]
                        .mean().sort_values().index.tolist())
    corr_colors = [_cat_color(c) for c in corruption_order]

    for i, prompt in enumerate(pr.index):
        sub = df_robust[df_robust["prompt"] == prompt]
        for j, corr in enumerate(corruption_order):
            val = sub[sub["corruption"] == corr]["robustness_drop_top1"].mean()
            if not np.isnan(val):
                ax2.scatter(j, i, s=55, c=[_cat_color(corr)],
                            alpha=0.82, edgecolors="white", linewidths=0.4, zorder=3)
                ax2.text(j, i + 0.28, f"{val:.2f}",
                         ha="center", va="bottom", fontsize=6,
                         color=TC_LIGHT, rotation=0)

    ax2.set_yticks(range(n))
    ax2.set_yticklabels([])
    ax2.set_xticks(range(len(corruption_order)))
    ax2.set_xticklabels(
        [c.replace("_", "\n") for c in corruption_order],
        fontsize=7, rotation=0, ha="center", color=TC_MID)
    ax2.set_ylim(-0.6, n - 0.4)
    ax2.set_xlim(-0.6, len(corruption_order) - 0.4)
    _title(ax2, "Per-corruption\nmean drop", size=9, pad=6)

    # Category legend for dots
    cat_patches = [mpatches.Patch(color=v, label=k, alpha=0.85)
                   for k, v in CATEGORY_PALETTE.items() if k != "Other"]
    ax2.legend(handles=cat_patches, loc="upper right",
               bbox_to_anchor=(1.02, 1.0), fontsize=6.5,
               title="Category", title_fontsize=7, ncol=1)

    fig.suptitle("Comprehensive Prompt Resilience Analysis — CLIP CIFAR-100",
                 fontsize=14, fontweight="bold", color=TC_DARK, y=1.01)
    _watermark(fig)
    _save(fig, os.path.join(save_dir, "prompt_resilience.png"))
    return pr


# ═══════════════════════════════════════════════════════════════════════════
# 3. CORRUPTION SEVERITY CURVES
# ═══════════════════════════════════════════════════════════════════════════

def plot_corruption_severity_curves(df_robust, save_dir):
    """
    Overview multi-line + per-corruption detail panels.

    Enhancements:
      • Category-coloured background strips behind each corruption line
      • Slope/rate-of-drop annotation at each line endpoint
      • AUC-drop (area between baseline and curve) shown in legend
      • Inset bar chart: mean AUC-drop per category
      • Individual plots: per-severity value labels + shaded confidence region
    """
    corruptions = df_robust["corruption"].unique()
    severities  = sorted(df_robust["severity"].unique())
    baseline    = df_robust["clean_top1"].mean()

    # Compute AUC drop for each corruption (area between baseline and curve)
    def auc_drop(corr):
        sub = (df_robust[df_robust["corruption"] == corr]
               .groupby("severity")["corrupted_top1"].mean())
        drops = baseline - sub.values
        return np.trapz(drops, sub.index)

    auc_drops = {c: auc_drop(c) for c in corruptions}

    # ── Overview ─────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(15, 6.5))
    _apply_theme(fig, ax)

    # Background category strips (vertical span between consecutive x-ticks is
    # not useful here; instead use subtle horizontal rule heights)
    for corruption in sorted(corruptions, key=lambda c: CORRUPTION_CATEGORIES.get(c, "Z")):
        sub = (df_robust[df_robust["corruption"] == corruption]
               .groupby("severity")["corrupted_top1"].mean())
        color = _cat_color(corruption)
        lbl   = (f"{corruption.replace('_', ' ').title()}"
                 f"  (AUC-drop={auc_drops[corruption]:.3f})")
        ax.plot(sub.index, sub.values,
                marker="o", ms=7, lw=2.2, color=color,
                label=lbl, zorder=4)
        # Shaded area under baseline
        ax.fill_between(sub.index, sub.values, baseline,
                        where=sub.values < baseline,
                        alpha=0.07, color=color, zorder=1)
        # Endpoint annotation: accuracy + slope
        last_sev  = sub.index[-1]
        last_val  = sub.values[-1]
        if len(sub) >= 2:
            slope = (sub.values[-1] - sub.values[-2]) / (sub.index[-1] - sub.index[-2])
            ax.annotate(
                f"{last_val:.3f}\n({slope:+.4f}/sev)",
                xy=(last_sev, last_val),
                xytext=(last_sev + 0.12, last_val),
                fontsize=6.5, color=color, va="center",
                arrowprops=dict(arrowstyle="-", color=color, lw=0.6))

    ax.axhline(baseline, ls="--", lw=1.5, color="#555",
               label=f"Clean baseline  ({baseline:.3f})", zorder=5)

    # Severity shading
    for s, sc in SEV_COLORS.items():
        ax.axvspan(s - 0.2, s + 0.2, color=sc, alpha=0.05, zorder=0)

    ax.set_xticks(severities)
    ax.set_xticklabels([f"Sev {s}" for s in severities], fontsize=9.5)
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    _xlabel(ax, "Corruption Severity Level")
    _ylabel(ax, "Top-1 Accuracy (%)")
    _title(ax, "Accuracy vs Corruption Severity — All Corruption Types", size=14)

    ax.legend(ncol=2, fontsize=8.2, loc="lower left",
              title="Corruption type  (AUC-drop = area of accuracy loss)",
              title_fontsize=8.5)

    # Inset: mean AUC-drop per category
    cat_auc = {}
    for c, a in auc_drops.items():
        cat = CORRUPTION_CATEGORIES.get(c, "Other")
        cat_auc.setdefault(cat, []).append(a)
    cat_auc_mean = {k: np.mean(v) for k, v in cat_auc.items()}
    cats = list(cat_auc_mean.keys())

    axin = inset_axes(ax, width="20%", height="36%",
                      loc="upper left", borderpad=1.5)
    axin.bar(cats, [cat_auc_mean[c] for c in cats],
             color=[CATEGORY_PALETTE.get(c, P["slate"]) for c in cats],
             edgecolor="none", width=0.6)
    axin.set_title("AUC-drop\nby category", fontsize=7, pad=4, color=TC_DARK,
                   fontweight="bold")
    axin.set_xticklabels(cats, fontsize=6, rotation=30, ha="right")
    axin.tick_params(labelsize=6)
    axin.set_facecolor("#F8F9FD")
    axin.spines["top"].set_visible(False)
    axin.spines["right"].set_visible(False)
    axin.spines["left"].set_color(SPINE_C)
    axin.spines["bottom"].set_color(SPINE_C)

    _stat_box(ax, [
        f"  Corruptions  : {len(corruptions)}",
        f"  Severity levels: {list(severities)}",
        f"  Clean baseline : {baseline:.4f}",
        f"  Max AUC-drop  : {max(auc_drops.values()):.4f}",
        f"  Min AUC-drop  : {min(auc_drops.values()):.4f}",
    ], x=0.99, y=0.18)

    _watermark(fig)
    _save(fig, os.path.join(save_dir, "severity_all_corruptions.png"))

    # ── Individual plots ──────────────────────────────────────────────────
    for corruption in corruptions:
        sub = (df_robust[df_robust["corruption"] == corruption]
               .groupby("severity")["corrupted_top1"]
               .agg(["mean", "std", "count"]).reset_index())
        color = _cat_color(corruption)
        cat   = CORRUPTION_CATEGORIES.get(corruption, "Other")

        fig2, ax2 = plt.subplots(figsize=(8, 4.8))
        _apply_theme(fig2, ax2)

        sem = sub["std"] / np.sqrt(sub["count"].clip(lower=1))
        ax2.fill_between(sub["severity"],
                         sub["mean"] - sem,
                         sub["mean"] + sem,
                         alpha=0.20, color=color, label="±SEM")
        ax2.fill_between(sub["severity"], sub["mean"], baseline,
                         where=sub["mean"] < baseline,
                         alpha=0.10, color=color)
        ax2.plot(sub["severity"], sub["mean"],
                 marker="o", ms=8, lw=2.5, color=color,
                 label=f"{corruption.replace('_',' ').title()}")
        ax2.axhline(baseline, ls="--", lw=1.2, color="#666",
                    label=f"Clean baseline ({baseline:.3f})")

        # Per-point annotations
        for _, row in sub.iterrows():
            drop_pct = (baseline - row["mean"]) / baseline * 100
            ax2.annotate(
                f"{row['mean']:.4f}\n(↓{drop_pct:.1f}%)",
                xy=(row["severity"], row["mean"]),
                xytext=(0, 16), textcoords="offset points",
                ha="center", fontsize=8.5, color=color, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=color, lw=0.7))

        ax2.set_xticks(severities)
        ax2.set_xticklabels([f"Severity {s}" for s in severities])
        ax2.set_ylim(0, min(1.22, baseline + 0.25))
        ax2.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=1))
        _xlabel(ax2, "Corruption Severity Level")
        _ylabel(ax2, "Top-1 Accuracy (%)")
        _title(ax2,
               f"Severity Curve  ·  {corruption.replace('_',' ').title()}"
               f"  [{cat}]", size=13)
        ax2.legend(fontsize=9, loc="lower left")

        _stat_box(ax2, [
            f"  Category : {cat}",
            f"  AUC-drop : {auc_drops[corruption]:.4f}",
            f"  Max drop : {baseline - sub['mean'].min():.4f}",
            f"  Sev1 acc : {sub.loc[sub['severity']==severities[0], 'mean'].values[0]:.4f}",
        ])

        fig2.text(0.5, -0.04,
                  f"Corruption: {corruption} · Category: {cat}"
                  f" · Clean baseline: {baseline:.4f}",
                  ha="center", fontsize=8, color=TC_LIGHT, style="italic")
        _watermark(fig2)
        _save(fig2, os.path.join(save_dir, f"severity_{corruption}.png"))


# ═══════════════════════════════════════════════════════════════════════════
# 4. PROMPT × CORRUPTION HEATMAP
# ═══════════════════════════════════════════════════════════════════════════

def plot_prompt_corruption_heatmap(df_robust, save_dir):
    """
    Annotated heatmap with marginal ranking bars.

    Enhancements:
      • Row marginal: avg robustness drop (right)
      • Column marginal: avg robustness drop (top)
      • Best cell per column highlighted with ★
      • Worst cell per column highlighted with ▼
      • Corruption category colour strips with full names
      • Prompt resilience rank shown on left margin
    """
    # Bug 3.2 fix: exclude linear_probe rows — this is a prompt comparison chart;
    # the probe row would appear as a spurious entry mixed with CLIP prompts.
    df_robust = df_robust[df_robust["prompt"] != "linear_probe"].copy()

    pivot = (df_robust
             .groupby(["prompt", "corruption"])["robustness_drop_top1"]
             .mean().unstack())

    col_order = sorted(pivot.columns,
                       key=lambda c: (CORRUPTION_CATEGORIES.get(c, "Z"), c))
    pivot = pivot[col_order]

    # Sort rows by mean drop (ascending = most resilient on top)
    row_mean  = pivot.mean(axis=1)
    pivot     = pivot.loc[row_mean.sort_values().index]
    row_mean  = row_mean[pivot.index]

    nrows, ncols = len(pivot), len(pivot.columns)

    # Build figure with GridSpec for marginals
    fig = plt.figure(figsize=(max(14, ncols * 1.7), max(7, nrows * 0.8)))
    fig.patch.set_facecolor(BG_FIG)
    gs = gridspec.GridSpec(2, 2,
                           width_ratios=[ncols, 1.2],
                           height_ratios=[0.6, nrows],
                           hspace=0.04, wspace=0.04,
                           left=0.16, right=0.94,
                           top=0.88, bottom=0.12)

    ax_top  = fig.add_subplot(gs[0, 0])   # column marginal (top)
    ax_main = fig.add_subplot(gs[1, 0])   # heatmap
    ax_right= fig.add_subplot(gs[1, 1])   # row marginal (right)
    # ax_blank= fig.add_subplot(gs[0, 1])  unused
    for ax in [ax_top]:
        ax.set_facecolor(BG_AX)
    ax_right.set_facecolor(BG_AX)

    # ── Main heatmap ─────────────────────────────────────────────────────
    vmax = float(np.nanmax(pivot.values))
    sns.heatmap(pivot,
                annot=True, fmt=".3f",
                cmap=CMAP_HEATMAP,
                vmin=0, vmax=vmax,
                linewidths=0.45, linecolor="#EEF0F7",
                ax=ax_main,
                annot_kws={"size": 8, "color": "#1A1A2E", "weight": "bold"},
                cbar=False)  # we draw our own below

    # Best / Worst cell markers
    col_arrays = pivot.values
    for j in range(ncols):
        col_vals = col_arrays[:, j]
        best_row  = np.nanargmin(col_vals)
        worst_row = np.nanargmax(col_vals)
        ax_main.text(j + 0.88, best_row + 0.22, "★",
                     ha="right", va="top", fontsize=9,
                     color=P["green"], fontweight="bold")
        ax_main.text(j + 0.88, worst_row + 0.85, "▼",
                     ha="right", va="bottom", fontsize=8,
                     color=P["coral"], fontweight="bold")

    # Y-tick labels with rank prefix
    row_labels = [f"#{i+1:02d}  {_short(p, 30)}" for i, p in enumerate(pivot.index)]
    ax_main.set_yticklabels(row_labels, rotation=0, ha="right",
                            fontsize=8, color=TC_MID)
    ax_main.set_xticklabels(
        [c.replace("_", "\n") for c in pivot.columns],
        rotation=0, ha="center", fontsize=8.5, color=TC_MID)
    _xlabel(ax_main, "Corruption Type")
    ax_main.set_ylabel("")

    # Category colour strips above columns
    for j, col in enumerate(pivot.columns):
        cat   = CORRUPTION_CATEGORIES.get(col, "Other")
        color = CATEGORY_PALETTE.get(cat, "#CCC")
        ax_main.add_patch(mpatches.FancyBboxPatch(
            (j + 0.05, nrows + 0.08), 0.9, 0.65,
            boxstyle="round,pad=0.02",
            transform=ax_main.transData,
            color=color, alpha=0.88, clip_on=False, zorder=6))
        ax_main.text(j + 0.5, nrows + 0.41, cat[:4].upper(),
                     ha="center", va="center", fontsize=6.5,
                     color="white", fontweight="bold",
                     transform=ax_main.transData, clip_on=False, zorder=7)

    # Standalone colorbar
    sm = plt.cm.ScalarMappable(cmap=CMAP_HEATMAP, norm=Normalize(0, vmax))
    sm.set_array([])
    cax = inset_axes(ax_main, width="2%", height="60%",
                     loc="center right", bbox_to_anchor=(0.30, 0, 1, 1),
                     bbox_transform=ax_main.transAxes, borderpad=0)
    cb  = fig.colorbar(sm, cax=cax)
    cb.set_label("Robustness Drop (Top-1)", fontsize=8)
    cb.ax.tick_params(labelsize=7.5)

    # ── Column marginal (top) ─────────────────────────────────────────────
    col_means = pivot.mean(axis=0)
    col_colors= [_cat_color(c) for c in pivot.columns]
    ax_top.bar(range(ncols), col_means.values,
               color=col_colors, edgecolor="none", width=0.7, zorder=3)
    for i, v in enumerate(col_means.values):
        ax_top.text(i, v + 0.001, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=7, color=TC_MID)
    ax_top.set_xlim(-0.5, ncols - 0.5)
    ax_top.set_xticks([])
    ax_top.set_ylim(0, col_means.max() * 1.5)
    ax_top.set_ylabel("Mean\ndrop", fontsize=7.5, color=TC_MID, labelpad=4)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.spines["left"].set_color(SPINE_C)
    ax_top.spines["bottom"].set_color(SPINE_C)
    ax_top.tick_params(labelsize=7)
    ax_top.set_title("Mean robustness drop per corruption type  ▲",
                     fontsize=9, color=TC_DARK, pad=6)

    # ── Row marginal (right) ──────────────────────────────────────────────
    colors_r = [CMAP_RESILIENCE(
        (v - row_mean.min()) / max(row_mean.max() - row_mean.min(), 1e-9))
        for v in row_mean.values]
    ax_right.barh(range(nrows), row_mean.values,
                  color=colors_r, edgecolor="none", height=0.65, zorder=3)
    for i, v in enumerate(row_mean.values):
        ax_right.text(v + 0.001, i, f"{v:.3f}",
                      va="center", ha="left", fontsize=7, color=TC_MID)
    ax_right.set_ylim(-0.5, nrows - 0.5)
    ax_right.set_yticks([])
    ax_right.set_xlim(0, row_mean.max() * 2.2)
    ax_right.set_xlabel("Mean drop ▶", fontsize=7.5, color=TC_MID)
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["right"].set_visible(False)
    ax_right.spines["left"].set_color(SPINE_C)
    ax_right.spines["bottom"].set_color(SPINE_C)
    ax_right.tick_params(labelsize=7)

    # Category legend
    cat_patches = [mpatches.Patch(color=v, label=k, alpha=0.88)
                   for k, v in CATEGORY_PALETTE.items() if k != "Other"]
    cat_patches += [
        plt.Line2D([0], [0], marker="*", color="w",
                   markerfacecolor=P["green"], ms=9, label="★ Best in col."),
        plt.Line2D([0], [0], marker="v", color="w",
                   markerfacecolor=P["coral"], ms=8, label="▼ Worst in col."),
    ]
    fig.legend(handles=cat_patches, loc="lower center",
               ncol=len(cat_patches), fontsize=8,
               title="Corruption category", title_fontsize=9,
               bbox_to_anchor=(0.5, -0.01), framealpha=0.92)

    fig.suptitle(
        "Prompt × Corruption Robustness Drop Heatmap  "
        "·  Rows sorted by resilience (best at top)",
        fontsize=14, fontweight="bold", color=TC_DARK, y=0.97)
    _watermark(fig)
    fig.savefig(os.path.join(save_dir, "prompt_corruption_heatmap.png"),
                dpi=DPI, bbox_inches="tight", facecolor=BG_FIG)
    plt.close(fig)
    print(f"  ✔  prompt_corruption_heatmap.png")


# ═══════════════════════════════════════════════════════════════════════════
# 5. TOP-1 vs TOP-5 SCATTER
# ═══════════════════════════════════════════════════════════════════════════

def plot_top1_vs_top5(df_clean, save_dir):
    """
    Scatter: Top-1 vs Top-5, bubble = gap.

    Enhancements:
      • Regression line + Pearson r²  annotation
      • Quadrant analysis: gap < median vs ≥ median
      • Colour encodes Top-1 rank (blue gradient)
      • Histogram marginals (top + right)
      • Arrow from worst→best prompt highlighted
    """
    df = df_clean.copy().reset_index(drop=True)
    df["gap"] = df["top5"] - df["top1"]
    df["rank_color"] = (df["top1"] - df["top1"].min()) / max(
        df["top1"].max() - df["top1"].min(), 1e-9)

    fig = plt.figure(figsize=(11, 9))
    gs  = gridspec.GridSpec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4],
                            hspace=0.04, wspace=0.04)
    ax_main  = fig.add_subplot(gs[1, 0])
    ax_top   = fig.add_subplot(gs[0, 0], sharex=ax_main)
    ax_right = fig.add_subplot(gs[1, 1], sharey=ax_main)
    for a in [ax_main, ax_top, ax_right]:
        a.set_facecolor(BG_AX)
    fig.patch.set_facecolor(BG_FIG)
    _apply_theme(fig)
    for ax in [ax_main, ax_top, ax_right]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        _spine(ax)

    # Main scatter
    sc = ax_main.scatter(df["top1"], df["top5"],
                         s=df["gap"] * 1800 + 80,
                         c=df["rank_color"], cmap=CMAP_CLEAN,
                         edgecolors=P["slate"], linewidths=0.7,
                         alpha=0.90, zorder=5)

    # Number labels only (avoids text overlap); legend table maps numbers to prompts
    for idx, (_, row) in enumerate(df.iterrows()):
        ax_main.text(row["top1"] + 0.0005, row["top5"] + 0.0012,
                     str(idx + 1), fontsize=7.5, fontweight="bold",
                     color=TC_DARK, zorder=7)

    # Diagonal (Top-1 = Top-5)
    lo = min(df["top1"].min(), df["top5"].min()) - 0.04
    hi = max(df["top1"].max(), df["top5"].max()) + 0.04
    ax_main.plot([lo, hi], [lo, hi], "--", lw=1.1, color=P["slate"],
                 alpha=0.8, label="Top-1 = Top-5")
    ax_main.fill_between([lo, hi], [lo, hi], [lo, lo],
                         alpha=0.04, color=P["coral"])

    # Regression line
    m  = np.polyfit(df["top1"], df["top5"], 1)
    xr = np.linspace(df["top1"].min(), df["top1"].max(), 100)
    ax_main.plot(xr, np.polyval(m, xr), "-", lw=1.5,
                 color=P["coral"], alpha=0.8, label="Regression line")
    r  = _safe_pearsonr(df["top1"].values, df["top5"].values)
    ax_main.text(0.04, 0.96, f"Pearson r = {r:.4f}\nr² = {r**2:.4f}",
                 transform=ax_main.transAxes, fontsize=8.5, color=TC_MID,
                 va="top",
                 bbox=dict(boxstyle="round,pad=0.4", facecolor="#F4F6FC",
                           edgecolor=SPINE_C, alpha=0.9))

    # Arrow: worst → best
    idx_best  = df["top1"].idxmax()
    idx_worst = df["top1"].idxmin()
    ax_main.annotate("",
        xy=(df.loc[idx_best,  "top1"], df.loc[idx_best,  "top5"]),
        xytext=(df.loc[idx_worst, "top1"], df.loc[idx_worst, "top5"]),
        arrowprops=dict(arrowstyle="->", color=P["gold"], lw=1.5,
                        connectionstyle="arc3,rad=0.2"))
    ax_main.text(df.loc[idx_best, "top1"] - 0.01,
                 df.loc[idx_best, "top5"] + 0.008,
                 "Best", fontsize=8, color=P["gold"], fontweight="bold")

    # Colorbar
    cb = fig.colorbar(sc, ax=ax_main, fraction=0.025, pad=0.01)
    cb.set_label("Top-1 rank (normalised)", fontsize=8.5)
    cb.ax.tick_params(labelsize=8)

    ax_main.legend(loc="lower right", fontsize=8.5)
    _xlabel(ax_main, "Top-1 Accuracy")
    _ylabel(ax_main, "Top-5 Accuracy")
    # Tight axis limits around data
    pad = 0.008
    ax_main.set_xlim(df["top1"].min() - pad, df["top1"].max() + pad)
    ax_main.set_ylim(df["top5"].min() - pad, df["top5"].max() + pad)
    ax_main.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=1))
    ax_main.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=1))

    # Marginals
    ax_top.hist(df["top1"], bins=8, color=P["blue"],
                alpha=0.55, edgecolor="white", lw=0.5)
    ax_top.set_ylabel("Count", fontsize=8)
    ax_top.tick_params(labelbottom=False, labelsize=8)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)

    ax_right.hist(df["top5"], bins=8, orientation="horizontal",
                  color=P["teal"], alpha=0.55, edgecolor="white", lw=0.5)
    ax_right.set_xlabel("Count", fontsize=8)
    ax_right.tick_params(labelleft=False, labelsize=8)
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["right"].set_visible(False)

    _stat_box(ax_main, [
        f"  n prompts : {len(df)}",
        f"  Mean gap  : {df['gap'].mean():.4f}",
        f"  Max gap   : {df['gap'].max():.4f}",
        f"  Min gap   : {df['gap'].min():.4f}",
        f"  Pearson r : {r:.4f}",
    ], x=0.99, y=0.44)

    fig.suptitle("Top-1 vs Top-5 Accuracy per Prompt Template  "
                 "·  Bubble size = Top-5 − Top-1 gap",
                 fontsize=13, fontweight="bold", color=TC_DARK, y=0.97)
    _watermark(fig)

    # Numbered prompt legend table below the figure
    legend_lines = [f"{i+1}. {row['prompt']}  (Top-1={row['top1']:.3f}, Top-5={row['top5']:.3f})"
                    for i, (_, row) in enumerate(df.iterrows())]
    ncols_leg = 2
    nrows_leg = int(np.ceil(len(legend_lines) / ncols_leg))
    col1 = legend_lines[:nrows_leg]
    col2 = legend_lines[nrows_leg:]
    for col_i, col_items in enumerate([col1, col2]):
        for row_i, txt in enumerate(col_items):
            fig.text(0.01 + col_i * 0.50, -0.03 - row_i * 0.022, txt,
                     fontsize=7.5, color=TC_MID, family="monospace")

    fig.savefig(os.path.join(save_dir, "top1_vs_top5_scatter.png"),
                dpi=DPI, bbox_inches="tight", facecolor=BG_FIG)
    plt.close(fig)
    print("  ✔  top1_vs_top5_scatter.png")


# ═══════════════════════════════════════════════════════════════════════════
# 6. CORRUPTION CATEGORY (HEATMAP + GROUPED BARS)
# ═══════════════════════════════════════════════════════════════════════════
def plot_corruption_category_robustness(df_robust, save_dir):
    """
    Replaces radar chart with two complementary views:
      A) Heatmap: prompt × corruption-category, cell = mean drop
      B) Grouped bar: same data as bars for exact value comparison
    Together they show which prompts are weak on which corruption categories.
    """
    # FIX 3c: keep linear_probe in the heatmap — rename it for a clean label
    df = df_robust.copy()
    df["prompt"] = df["prompt"].replace("linear_probe", "◉ linear_probe (fine-tuned)")
    df["category"] = df["corruption"].map(
        lambda c: CORRUPTION_CATEGORIES.get(c, "Other"))

    # Build pivot: rows=prompts, cols=categories, values=mean drop
    pivot = (df.groupby(["prompt", "category"])["robustness_drop_top1"]
               .mean().unstack(fill_value=0))

    # Sort rows by mean drop ascending (most resilient on top)
    pivot = pivot.loc[pivot.mean(axis=1).sort_values().index]
    short_labels = [_short(p, 32) for p in pivot.index]
    categories   = list(pivot.columns)
    cat_colors   = [CATEGORY_PALETTE.get(c, P["slate"]) for c in categories]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, max(7, len(pivot) * 0.55)),
                                    gridspec_kw={"width_ratios": [1.1, 1.6]})
    _apply_theme(fig, [ax1, ax2])

    # ── Panel A: Heatmap ──────────────────────────────────────────────────
    vmax = float(pivot.values.max())
    sns.heatmap(pivot,
                annot=True, fmt=".3f",
                cmap=CMAP_HEATMAP,
                vmin=0, vmax=vmax,
                linewidths=0.5, linecolor="#EEF0F7",
                ax=ax1,
                annot_kws={"size": 9, "weight": "bold", "color": "#1A1A2E"},
                cbar_kws={"shrink": 0.7, "label": "Mean Robustness Drop"})

    # Rank prefix on y-tick labels
    ax1.set_yticklabels(
        [f"#{i+1:02d}  {l}" for i, l in enumerate(short_labels)],
        rotation=0, ha="right", fontsize=9, color=TC_MID)
    ax1.set_xticklabels(
        [f"{c}\n({CATEGORY_PALETTE.get(c,'#888')})" for c in categories],
        rotation=0, ha="center", fontsize=9.5)

    # Recolour x-tick labels to category colour
    for tick, cat in zip(ax1.get_xticklabels(), categories):
        tick.set_text(cat)
        tick.set_color(CATEGORY_PALETTE.get(cat, TC_MID))
        tick.set_fontweight("bold")
    ax1.set_xticklabels(ax1.get_xticklabels())

    # Mark best (lowest) cell per column with ★
    for j, cat in enumerate(categories):
        best_row = int(pivot[cat].values.argmin())
        ax1.text(j + 0.85, best_row + 0.2, "★",
                 ha="right", va="top", fontsize=10,
                 color=P["green"], fontweight="bold")

    _title(ax1, "Drop per Prompt × Category\n★ = most resilient in column", size=12)
    ax1.set_xlabel("Corruption Category", fontsize=10, color=TC_MID)
    ax1.set_ylabel("")

    # ── Panel B: Grouped horizontal bars ─────────────────────────────────
    n_prompts = len(pivot)
    n_cats    = len(categories)
    bar_h     = 0.72 / n_cats
    y_base    = np.arange(n_prompts)

    for j, cat in enumerate(categories):
        offsets = y_base + (j - n_cats / 2 + 0.5) * bar_h
        vals    = pivot[cat].values
        ax2.barh(offsets, vals, bar_h * 0.88,
                 color=CATEGORY_PALETTE.get(cat, P["slate"]),
                 edgecolor="none", alpha=0.85,
                 label=cat, zorder=3)
        # Value labels on bars
        for k, v in enumerate(vals):
            if v > 0.005:
                ax2.text(v + 0.002, offsets[k], f"{v:.3f}",
                         va="center", ha="left", fontsize=7.5,
                         color=CATEGORY_PALETTE.get(cat, TC_MID),
                         fontweight="bold")

    # Overall mean line per prompt (dot marker)
    row_means = pivot.mean(axis=1).values
    ax2.scatter(row_means, y_base, marker="D", s=45,
                color=TC_DARK, zorder=6, label="Overall mean")
    for k, (v, y) in enumerate(zip(row_means, y_base)):
        ax2.text(v + 0.002, y + bar_h * n_cats / 2 + 0.04,
                 f"μ={v:.3f}", fontsize=7.5, color=TC_DARK,
                 va="bottom", fontweight="bold")

    ax2.set_yticks(y_base)
    ax2.set_yticklabels(
        [f"#{i+1:02d}  {l}" for i, l in enumerate(short_labels)],
        fontsize=9, color=TC_MID)
    ax2.set_ylim(-0.6, n_prompts - 0.4)
    ax2.set_xlim(0, pivot.values.max() * 1.35)
    ax2.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    _xlabel(ax2, "Mean Robustness Drop (Top-1)")
    _title(ax2, "Per-Category Drop by Prompt  ·  ◆ = overall mean", size=12)

    # Category legend
    cat_patches = [mpatches.Patch(color=CATEGORY_PALETTE.get(c, P["slate"]),
                                  label=c, alpha=0.88)
                   for c in categories]
    cat_patches.append(plt.Line2D([0], [0], marker="D", color="w",
                                  markerfacecolor=TC_DARK, ms=8,
                                  label="Overall mean drop"))
    ax2.legend(handles=cat_patches, fontsize=9, loc="lower right",
               title="Corruption category", title_fontsize=9.5,
               framealpha=0.93)

    _stat_box(ax2, [
        f"  n prompts    : {n_prompts}",
        f"  n categories : {n_cats}",
        f"  Global mean  : {df['robustness_drop_top1'].mean():.4f}",
        f"  Worst cat    : {pivot.mean(axis=0).idxmax()}",
        f"  Best cat     : {pivot.mean(axis=0).idxmin()}",
    ], x=0.99, y=0.98)

    fig.suptitle(
        "Prompt Resilience by Corruption Category  "
        "·  Rows sorted by overall resilience (rank #1 = most robust)",
        fontsize=14, fontweight="bold", color=TC_DARK, y=1.01)
    fig.text(0.5, -0.02,
             "Left: exact drop values per cell · Right: bars grouped by category · "
             "Lower = more robust · ★ = best prompt for that category",
             ha="center", fontsize=8.5, color=TC_LIGHT, style="italic")
    _watermark(fig)
    _save(fig, os.path.join(save_dir, "corruption_category_radar.png"))


# ═══════════════════════════════════════════════════════════════════════════
# 7. CLEAN vs CORRUPTED SCATTER
# ═══════════════════════════════════════════════════════════════════════════
def plot_clean_vs_corrupted_scatter(df_robust, save_dir):
    df         = df_robust.copy()
    corruptions= sorted(df["corruption"].unique())
    severities = sorted(df["severity"].unique())
    palette    = {c: _cat_color(c) for c in corruptions}
    baseline   = df["clean_top1"].mean()

    # ── Plot A: Lollipop chart — mean drop per corruption, split by severity ──
    # Much cleaner than scatter; shows direction + magnitude clearly
    fig, ax = plt.subplots(figsize=(13, 6))
    _apply_theme(fig, ax)

    corr_order = (df.groupby("corruption")["robustness_drop_top1"]
                  .mean().sort_values(ascending=False).index.tolist())
    x = np.arange(len(corr_order))
    sev_offsets = {1: -0.22, 3: 0.0, 5: 0.22}
    sev_labels  = {1: "Sev 1 (Low)", 3: "Sev 3 (Med)", 5: "Sev 5 (High)"}

    for sev in severities:
        sub = (df[df["severity"] == sev]
               .groupby("corruption")["corrupted_top1"].mean())
        xpos = x + sev_offsets.get(sev, 0)
        yvals = [sub.get(c, np.nan) for c in corr_order]
        # Stems
        for xi, yi in zip(xpos, yvals):
            if not np.isnan(yi):
                ax.plot([xi, xi], [yi, baseline], lw=1.5,
                        color=SEV_COLORS.get(sev, P["blue"]), alpha=0.6)
        # Dots
        ax.scatter(xpos, yvals,
                   s=90, color=SEV_COLORS.get(sev, P["blue"]),
                   marker=SEV_MARKERS.get(sev, "o"),
                   zorder=5, edgecolors="white", linewidths=0.6,
                   label=sev_labels.get(sev, f"Sev {sev}"))
        # Value labels on Sev 5 only to avoid clutter
        if sev == 5:
            for xi, yi, corr in zip(xpos, yvals, corr_order):
                if not np.isnan(yi):
                    ax.text(xi, max(yi - 0.018, 0.03), f"{yi:.3f}",
                            ha="center", va="top", fontsize=7.5,
                            color=SEV_COLORS[5], fontweight="bold")

    ax.axhline(baseline, color=P["coral"], lw=1.8, ls="--",
               label=f"Clean baseline ({baseline:.3f})", zorder=4)
    ax.fill_between([-0.5, len(corr_order) - 0.5],
                    [baseline] * 2, [0] * 2,
                    alpha=0.04, color=P["coral"])
    ax.text(len(corr_order) - 0.5, baseline + 0.005,
            "↑ Clean baseline", ha="right", fontsize=8.5,
            color=P["coral"], fontweight="bold")

    # Category colour strips under x-labels
    for i, corr in enumerate(corr_order):
        cat   = CORRUPTION_CATEGORIES.get(corr, "Other")
        color = CATEGORY_PALETTE.get(cat, "#CCC")
        ax.annotate(cat[:4].upper(),
                    xy=(x[i], 0), xycoords="data",
                    xytext=(0, -28), textcoords="offset points",
                    ha="center", fontsize=7.5, fontweight="bold",
                    color="white",
                    bbox=dict(boxstyle="round,pad=0.28",
                              facecolor=color, edgecolor="none"),
                    annotation_clip=False)

    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in corr_order],
                       fontsize=9, color=TC_MID)
    ax.set_ylim(0, baseline + 0.08)
    ax.set_xlim(-0.5, len(corr_order) - 0.5)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    _ylabel(ax, "Mean Corrupted Top-1 Accuracy (%)")
    _title(ax, "Accuracy Drop per Corruption  ·  Stems show gap from clean baseline", size=13)
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 1.22),
            ncol=4, framealpha=0.93,
            title="Severity level", title_fontsize=9.5)
    _stat_box(ax, [
        f"  Clean baseline : {baseline:.4f}",
        f"  Worst corruption: {corr_order[0]}",
        f"  Best corruption : {corr_order[-1]}",
        f"  n corruptions  : {len(corr_order)}",
    ], x=0.99, y=1.22, ha="right", va="top")
    _watermark(fig)
    _save(fig, os.path.join(save_dir, "scatter_by_corruption.png"))

    # ── Plot B: Heatmap — corruption × severity, cell = mean corrupted top1 ──
    # Shows interaction between corruption type and severity in one clean grid
    pivot = (df.groupby(["corruption", "severity"])["corrupted_top1"]
               .mean().unstack())
    pivot = pivot.loc[corr_order]   # same order as Plot A

    fig, ax = plt.subplots(figsize=(11, max(6, len(corr_order) * 0.65)))
    plt.subplots_adjust(left=0.22)
    _apply_theme(fig, ax)

    annot_data = pivot.copy()
    drop_data  = baseline - pivot   # how much each cell drops from baseline

    sns.heatmap(pivot,
                annot=True, fmt=".3f",
                cmap=LinearSegmentedColormap.from_list(
                    "acc", [P["coral"], "#F9FBFF", P["teal"]]),
                vmin=0, vmax=baseline,
                linewidths=0.5, linecolor="#EEF0F7",
                ax=ax,
                annot_kws={"size": 10, "weight": "bold"},
                cbar_kws={"label": "Mean Corrupted Top-1 Accuracy",
                          "shrink": 0.75})

    # Add drop annotation below each cell value
    for i, corr in enumerate(pivot.index):
        for j, sev in enumerate(pivot.columns):
            drop = drop_data.loc[corr, sev]
            ax.text(j + 0.5, i + 0.78, f"↓{drop:.3f}",
                    ha="center", va="center", fontsize=7.5,
                    color=P["coral"] if drop > 0.15 else TC_MID,
                    fontweight="bold")

    # Category colour strips on left of y-axis
    # for i, corr in enumerate(pivot.index):
    #     cat   = CORRUPTION_CATEGORIES.get(corr, "Other")
    #     color = CATEGORY_PALETTE.get(cat, "#CCC")
    #     ax.annotate("",
    #         xy=(-0.18, 1 - (i + 0.5) / len(pivot)),
    #         xycoords="axes fraction",
    #         xytext=(-0.26, 1 - (i + 0.5) / len(pivot)),
    #         textcoords="axes fraction",
    #         arrowprops=dict(arrowstyle="-", color=color, lw=5))

    ax.set_yticklabels([c.replace("_", " ").title() for c in pivot.index],
                       rotation=0, fontsize=9.5)
    ax.set_xticklabels([f"Severity {s}" for s in pivot.columns],
                       rotation=0, fontsize=10)
    ax.axhline(y=0, color="white", lw=2)
    _title(ax, "Corrupted Accuracy Heatmap  ·  ↓ = drop from clean baseline", size=13)
    ax.set_xlabel("Severity Level", fontsize=10.5, color=TC_MID)
    ax.set_ylabel("Corruption Type", fontsize=10.5, color=TC_MID)

    # Category legend
    # cat_patches = [mpatches.Patch(color=v, label=k, alpha=0.88)
    #                for k, v in CATEGORY_PALETTE.items() if k != "Other"]
    # ax.legend(handles=cat_patches, loc="lower center",
    #           bbox_to_anchor=(0.5, -0.22), ncol=5,
    #           fontsize=8, title="Category", title_fontsize=9,
    #           framealpha=0.93)

    fig.text(0.5, -0.04,
             f"Clean baseline = {baseline:.4f}  ·  "
             "Green = close to clean  ·  Red = heavily degraded",
             ha="center", fontsize=8.5, color=TC_LIGHT, style="italic")
    _watermark(fig)
    _save(fig, os.path.join(save_dir, "scatter_by_severity.png"))

    # ── Plot C: Slope chart — clean → corrupted per corruption at each severity ─
    # Shows the trajectory of degradation; much more readable than a scatter
    fig, axes = plt.subplots(1, len(severities),
                             figsize=(5 * len(severities), 7),
                             sharey=True)
    fig.patch.set_facecolor(BG_FIG)
    if len(severities) == 1:
        axes = [axes]

    for ax, sev in zip(axes, severities):
        ax.set_facecolor(BG_AX)
        _spine(ax)
        ax.axhline(baseline, color=P["coral"], lw=1.4, ls="--", alpha=0.8)
        ax.text(0.5, baseline + 0.008, f"Clean {baseline:.3f}",
                ha="center", fontsize=7.5, color=P["coral"],
                transform=ax.get_yaxis_transform())

        sub = df[df["severity"] == sev]
        corr_means = sub.groupby("corruption")["corrupted_top1"].mean()

        # REPLACE WITH:
        texts = []
        for i, corr in enumerate(corr_order):
            if corr not in corr_means:
                continue
            val   = corr_means[corr]
            color = palette[corr]
            drop  = baseline - val
            # Vertical slope line
            ax.plot([0.3, 0.7], [baseline, val], lw=2.2,
                    color=color, alpha=0.85, zorder=4)
            ax.scatter([0.3], [baseline], s=55, color=color,
                       zorder=5, edgecolors="white", lw=0.5)
            ax.scatter([0.7], [val], s=55,
                       marker=SEV_MARKERS.get(sev, "o"),
                       color=color, zorder=5,
                       edgecolors="white", lw=0.5)
            # Collect label for adjustText
            t = ax.text(0.80, val,
                    f"{corr.replace('_',' ').title()}  {val:.3f} (↓{drop:.3f})",
                    va="center", ha="left", fontsize=6.0,
                    color=color, fontweight="bold")
            texts.append(t)

        if HAS_ADJUSTTEXT and texts:
            adjust_text(texts, ax=ax,
                        only_move={"text": "y"},
                        autoalign="y",
                        expand_text=(1.0, 1.4),
                        force_text=(0, 0.5))
            # Force all labels back to x=0.80 after adjustText moves them
            for t in texts:
                t.set_x(0.80)
                t.set_ha("left")

        ax.set_xlim(0, 2.2)
        pad = 0.04
        ax.set_ylim(
            df[df["severity"] == sev]["corrupted_top1"].min() - pad,
            baseline + pad)
        ax.set_xticks([0.3, 0.7])
        ax.set_xticklabels(["Clean", f"Sev {sev}"], fontsize=10,
                           fontweight="bold", color=TC_MID)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
        _title(ax, f"Severity {sev}\n({sev_labels.get(sev,'')})", size=11)
        ax.grid(axis="y", color="#E4E8F0", lw=0.6)

    fig.suptitle(
        "Clean → Corrupted Accuracy Slope  ·  Each line = one corruption type",
        fontsize=13, fontweight="bold", color=TC_DARK, y=1.01)
    fig.text(0.5, -0.02,
             "Each panel shows how accuracy drops from clean baseline at that severity level  ·  "
             "Steeper slope = more damage",
             ha="center", fontsize=8.5, color=TC_LIGHT, style="italic")
    _watermark(fig)
    _save(fig, os.path.join(save_dir, "scatter_corruption_summary.png"))



# def plot_clean_vs_corrupted_scatter(df_robust, save_dir):
#     df         = df_robust.copy()
#     corruptions= df["corruption"].unique()
#     severities = sorted(df["severity"].unique())
#     palette    = {c: _cat_color(c) for c in corruptions}
#     pad        = 0.02
#     x_lo = df["clean_top1"].min() - pad
#     x_hi = df["clean_top1"].max() + pad
#     y_lo = df["corrupted_top1"].min() - pad
#     y_hi = df["corrupted_top1"].max() + pad

#     # ── Plot A: Clean vs Corrupted by CORRUPTION TYPE ─────────────────────
#     fig, ax = plt.subplots(figsize=(10, 8))
#     _apply_theme(fig, ax)
#     for corr in corruptions:
#         pts = df[df["corruption"] == corr]
#         ax.scatter(pts["clean_top1"], pts["corrupted_top1"],
#                    color=palette[corr], s=50, alpha=0.72,
#                    edgecolors="white", linewidths=0.4, zorder=4,
#                    label=corr.replace("_", " ").title())
#     lo = min(x_lo, y_lo); hi = max(x_hi, y_hi)
#     ax.plot([lo, hi], [lo, hi], "--", lw=1.2, color="#777", alpha=0.8, label="No degradation")
#     ax.fill_between([lo, hi], [lo, hi], [lo, lo], alpha=0.05, color=P["coral"])
#     ax.text(0.72, 0.08, "← Performance loss zone", fontsize=8.5,
#             color=P["coral"], alpha=0.75, transform=ax.transAxes)
#     ax.set_xlim(x_lo, x_hi); ax.set_ylim(y_lo, y_hi)
#     ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
#     ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
#     _xlabel(ax, "Clean Top-1 Accuracy (%)"); _ylabel(ax, "Corrupted Top-1 Accuracy (%)")
#     _title(ax, "Clean vs Corrupted — Coloured by Corruption Type", size=13)
#     ax.legend(ncol=2, fontsize=8.5, loc="upper left",
#               title="Corruption type", title_fontsize=9, framealpha=0.93)
#     _stat_box(ax, [
#         f"  Mean drop : {(df['clean_top1']-df['corrupted_top1']).mean():.4f}",
#         f"  Max drop  : {(df['clean_top1']-df['corrupted_top1']).max():.4f}",
#         f"  n points  : {len(df)}",
#     ])
#     _watermark(fig)
#     _save(fig, os.path.join(save_dir, "scatter_by_corruption.png"))

#     # ── Plot B: Clean vs Corrupted by SEVERITY ────────────────────────────
#     fig, ax = plt.subplots(figsize=(10, 8))
#     _apply_theme(fig, ax)
#     sev_labels = {1: "Low (Sev 1)", 3: "Medium (Sev 3)", 5: "High (Sev 5)"}
#     for sev in severities:
#         pts = df[df["severity"] == sev]
#         ax.scatter(pts["clean_top1"], pts["corrupted_top1"],
#                    color=SEV_COLORS.get(sev, P["blue"]),
#                    marker=SEV_MARKERS.get(sev, "o"),
#                    s=55, alpha=0.75, edgecolors="white", linewidths=0.4,
#                    zorder=4, label=sev_labels.get(sev, f"Sev {sev}"))
#     ax.plot([lo, hi], [lo, hi], "--", lw=1.2, color="#777", alpha=0.8, label="No degradation")
#     ax.fill_between([lo, hi], [lo, hi], [lo, lo], alpha=0.05, color=P["coral"])
#     # Mean drop arrows per severity — spread horizontally
#     for idx, sev in enumerate(severities):
#         sub = df[df["severity"] == sev]
#         mc  = sub["clean_top1"].mean()
#         mcp = sub["corrupted_top1"].mean()
#         x_pos = mc + idx * 0.005
#         ax.annotate("", xy=(x_pos, mcp), xytext=(x_pos, mc),
#                     arrowprops=dict(arrowstyle="->",
#                                    color=SEV_COLORS.get(sev, P["blue"]), lw=2.0))
#         ax.text(x_pos + 0.004, (mc + mcp) / 2,
#                 f"Sev {sev}  ↓{mc - mcp:.3f}",
#                 fontsize=8, color=SEV_COLORS.get(sev, P["blue"]), va="center")
#     ax.set_xlim(x_lo, x_hi); ax.set_ylim(y_lo, y_hi)
#     ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
#     ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
#     _xlabel(ax, "Clean Top-1 Accuracy (%)"); _ylabel(ax, "Corrupted Top-1 Accuracy (%)")
#     _title(ax, "Clean vs Corrupted — Coloured by Severity Level", size=13)
#     ax.legend(ncol=1, fontsize=9, loc="upper left",
#               title="Severity", title_fontsize=9, framealpha=0.93)
#     _stat_box(ax, [
#         f"  Sev 1 mean drop : {(df[df['severity']==1]['clean_top1']-df[df['severity']==1]['corrupted_top1']).mean():.4f}",
#         f"  Sev 3 mean drop : {(df[df['severity']==3]['clean_top1']-df[df['severity']==3]['corrupted_top1']).mean():.4f}",
#         f"  Sev 5 mean drop : {(df[df['severity']==5]['clean_top1']-df[df['severity']==5]['corrupted_top1']).mean():.4f}",
#     ])
#     _watermark(fig)
#     _save(fig, os.path.join(save_dir, "scatter_by_severity.png"))

#     # ── Plot C: Mean corrupted accuracy per corruption (summary bar) ──────
#     fig, ax = plt.subplots(figsize=(11, 6))
#     _apply_theme(fig, ax)
#     corr_summary = (df.groupby("corruption")
#                     .agg(mean_clean=("clean_top1", "mean"),
#                          mean_corrupted=("corrupted_top1", "mean"),
#                          mean_drop=("robustness_drop_top1", "mean"))
#                     .sort_values("mean_drop", ascending=False)
#                     .reset_index())
#     x = np.arange(len(corr_summary))
#     bars = ax.bar(x, corr_summary["mean_corrupted"],
#                   color=[palette[c] for c in corr_summary["corruption"]],
#                   edgecolor="none", width=0.55, zorder=3)
#     ax.axhline(corr_summary["mean_clean"].mean(), ls="--", lw=1.5,
#                color=P["coral"], label=f"Clean baseline ({corr_summary['mean_clean'].mean():.3f})")
#     for i, (bar, row) in enumerate(zip(bars, corr_summary.itertuples())):
#         ax.text(bar.get_x() + bar.get_width() / 2,
#                 bar.get_height() + 0.005,
#                 f"{row.mean_corrupted:.3f}\n(↓{row.mean_drop:.3f})",
#                 ha="center", va="bottom", fontsize=8, fontweight="bold", color=TC_DARK)
#     ax.set_xticks(x)
#     ax.set_xticklabels([c.replace("_", "\n") for c in corr_summary["corruption"]],
#                        fontsize=9, color=TC_MID)
#     ax.set_ylim(0, corr_summary["mean_clean"].mean() + 0.12)
#     ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
#     _ylabel(ax, "Mean Corrupted Top-1 Accuracy (%)")
#     _title(ax, "Mean Accuracy per Corruption Type  ·  Sorted by Impact (worst first)", size=13)
#     ax.legend(fontsize=9, loc="lower right")
#     _watermark(fig)
#     _save(fig, os.path.join(save_dir, "scatter_corruption_summary.png"))


# ═══════════════════════════════════════════════════════════════════════════
# 8. SEVERITY GROUPED BARS
# ═══════════════════════════════════════════════════════════════════════════

def plot_severity_grouped_bars(df_robust, save_dir):
    """
    Grouped bar chart: x = corruption, groups = severity, y = corrupted Top-1.

    Enhancements:
      • Corruption category colour strip above x-axis labels
      • Percentage drop from baseline annotated on each bar
      • Baseline reference line with ±5 % band
      • Δ (sev1 → sev5) annotation connecting first and last severity bar
      • Secondary axis showing absolute drop magnitude
    """
    severities = sorted(df_robust["severity"].unique())
    pivot      = (df_robust.groupby(["corruption", "severity"])["corrupted_top1"]
                  .mean().unstack(fill_value=np.nan))
    baseline   = df_robust["clean_top1"].mean()

    corruptions = list(pivot.index)
    n_corr      = len(corruptions)
    n_sev       = len(severities)
    sev_colors  = [CMAP_SEVERITY(i / max(n_sev - 1, 1)) for i in range(n_sev)]

    x     = np.arange(n_corr)
    width = 0.68 / n_sev

    fig, ax = plt.subplots(figsize=(max(14, n_corr * 1.5), 7.5))
    _apply_theme(fig, ax)

    for i, sev in enumerate(severities):
        offsets = x + (i - n_sev / 2 + 0.5) * width
        vals    = [pivot.loc[c, sev] if sev in pivot.columns else np.nan
                   for c in corruptions]
        bars = ax.bar(offsets, vals, width,
                      label=f"Severity {sev}",
                      color=sev_colors[i],
                      edgecolor="white", linewidth=0.4, zorder=3)
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                drop_pct = (baseline - v) / baseline * 100
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.005,
                        f"{v:.3f}\n(↓{drop_pct:.1f}%)",
                        ha="center", va="bottom",
                        fontsize=5.5, rotation=90, color=TC_MID,
                        fontweight="bold")

    # Baseline + ±5% band
    ax.axhline(baseline, ls="--", lw=1.5, color=P["coral"], zorder=5,
               label=f"Clean baseline ({baseline:.3f})")
    ax.axhspan(baseline * 0.95, baseline, color=P["amber"], alpha=0.06,
               zorder=0, label="5% tolerance")

    # Δ annotation: sev1 → sev_last for each corruption
    for i_c, corr in enumerate(corruptions):
        try:
            v1 = pivot.loc[corr, severities[0]]
            vn = pivot.loc[corr, severities[-1]]
            if not (np.isnan(v1) or np.isnan(vn)):
                x1 = x[i_c] + (0 - n_sev / 2 + 0.5) * width
                xn = x[i_c] + (n_sev - 1 - n_sev / 2 + 0.5) * width
                y_conn = min(v1, vn) - 0.025
                ax.annotate("",
                    xy=(xn, vn), xytext=(x1, v1),
                    arrowprops=dict(arrowstyle="->", color="#888", lw=0.8,
                                    connectionstyle="arc3,rad=-0.2"))
                # REPLACE WITH:
                ax.text((x1 + xn) / 2, y_conn,
                        f"Δ={vn-v1:+.3f}",
                        ha="center", va="top", fontsize=6.5, color="#E05A3A",
                        fontweight="bold")
        except (KeyError, ValueError):
            pass

    # X-axis: corruption name labels, category shown via tick color
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in corruptions],
                       fontsize=9, ha="center", color=TC_MID)
    # Category color strips — placed inside axes at y bottom via axhspan per group
    # Use text annotations just below x-ticks (in axes fraction coords)
    for i_c, corr in enumerate(corruptions):
        cat   = CORRUPTION_CATEGORIES.get(corr, "Other")
        color = CATEGORY_PALETTE.get(cat, "#CCC")
        # Coloured pill above x-axis tick label, using inset text in axes coords
        ax.annotate(cat[:4].upper(),
                    xy=(x[i_c], 0), xycoords="data",
                    xytext=(0, -32), textcoords="offset points",
                    ha="center", va="top", fontsize=7.5,
                    fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor=color,
                              edgecolor="none", alpha=0.88),
                    annotation_clip=False)

    ax.set_ylim(0, min(1.22, baseline + 0.22))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    _ylabel(ax, "Corrupted Top-1 Accuracy (%)")
    _title(ax,
           "Accuracy by Corruption Type and Severity Level  "
           "·  Colour intensity = severity", size=13)

    # Severity legend + category legend
    sev_leg = [mpatches.Patch(color=sev_colors[i], label=f"Severity {s}")
               for i, s in enumerate(severities)]
    cat_leg = [mpatches.Patch(color=v, label=k, alpha=0.85)
               for k, v in CATEGORY_PALETTE.items() if k != "Other"]
    ax.legend(handles=sev_leg + cat_leg,
              ncol=n_sev + len(cat_leg), fontsize=8.5,
              loc="upper center", bbox_to_anchor=(0.5, 1.00),
              title="Severity / Corruption category",
              title_fontsize=9)

    _stat_box(ax, [
        f"  Clean baseline : {baseline:.4f}",
        f"  n corruptions  : {n_corr}",
        f"  n severities   : {n_sev}",
        f"  n prompts      : {df_robust['prompt'].nunique()}",
    ])

    _watermark(fig)
    _save(fig, os.path.join(save_dir, "severity_grouped_bars.png"))


# ═══════════════════════════════════════════════════════════════════════════
# 9. RESILIENCE SCORE DISTRIBUTION
# ═══════════════════════════════════════════════════════════════════════════

def plot_resilience_score_distribution(df_robust, save_dir):
    """
    3-panel figure: overall histogram + KDE, per-corruption violin, per-severity box.

    Enhancements:
      • Mean / median / P10 / P90 lines on histogram
      • Shaded percentile bands
      • Violin: inner quartile box + jittered strip
      • Severity box: colour-coded, with notch and outlier annotation
    """
    drops = df_robust["robustness_drop_top1"].dropna()

    fig, axes = plt.subplots(1, 3, figsize=(19, 7),
                             gridspec_kw={"width_ratios": [2, 2.5, 1.3]})
    _apply_theme(fig, axes)

    # ── Panel 1: Overall histogram + KDE ─────────────────────────────────
    ax = axes[0]
    n_bins = min(30, max(12, len(drops) // 10))
    ax.hist(drops, bins=n_bins, color=P["blue"], edgecolor="white",
            lw=0.4, alpha=0.60, density=True, zorder=3, label="Distribution")

    # KDE overlay
    try:
        from scipy.stats import gaussian_kde
        kde  = gaussian_kde(drops, bw_method="scott")
        xkde = np.linspace(drops.min(), drops.max(), 300)
        ax.plot(xkde, kde(xkde), lw=2.5, color=P["purple"], label="KDE", zorder=4)
    except ImportError:
        pass

    # Statistical reference lines
    stats = {
        "Mean":   (drops.mean(),   P["coral"],  "--", 1.6),
        "Median": (drops.median(), P["amber"],  ":",  1.6),
        "P10":    (np.percentile(drops, 10), P["green"], "-.", 1.1),
        "P90":    (np.percentile(drops, 90), P["pink"],  "-.", 1.1),
    }
    for label, (val, color, ls, lw) in stats.items():
        ax.axvline(val, color=color, lw=lw, ls=ls, zorder=5,
                   label=f"{label} = {val:.4f}")

    # Percentile shading
    ax.axvspan(np.percentile(drops, 10), np.percentile(drops, 90),
               color=P["slate"], alpha=0.05, label="P10–P90 range")

    ax.legend(fontsize=8, loc="upper right")
    _xlabel(ax, "Robustness Drop (Top-1)")
    _ylabel(ax, "Density")
    _title(ax, "Overall Drop Distribution", size=12)
    _stat_box(ax, [
        f"  n = {len(drops)}",
        f"  Mean   {drops.mean():.4f}",
        f"  Std    {drops.std():.4f}",
        f"  Median {drops.median():.4f}",
        f"  P10    {np.percentile(drops, 10):.4f}",
        f"  P90    {np.percentile(drops, 90):.4f}",
    ], x=0.02, y=0.98, ha="left")

    # ── Panel 2: Per-corruption violin ───────────────────────────────────
    ax2 = axes[1]
    order   = (df_robust.groupby("corruption")["robustness_drop_top1"]
               .mean().sort_values().index.tolist())
    palette = {c: _cat_color(c) for c in order}

    sns.violinplot(data=df_robust, x="robustness_drop_top1", y="corruption",
                   order=order, palette=palette,
                   inner="quart", density_norm="width",
                   ax=ax2, linewidth=0.9, saturation=0.85, cut=0)

    # Jittered strip
    sns.stripplot(data=df_robust, x="robustness_drop_top1", y="corruption",
                  order=order, palette=palette, size=2.5, alpha=0.35,
                  jitter=True, ax=ax2, zorder=5)

    # Mean markers
    for i, corr in enumerate(order):
        m = df_robust[df_robust["corruption"] == corr]["robustness_drop_top1"].mean()
        ax2.scatter(m, i, marker="D", s=28, color="white",
                    edgecolors=palette[corr], linewidths=1.3, zorder=6)
        ax2.text(m + 0.002, i - 0.32, f"μ={m:.3f}",
                 va="top", fontsize=7, color=palette[corr])

    ax2.set_yticklabels(
        [c.replace("_", " ").title() for c in order],
        fontsize=8.5)
    # Clip x-axis to exclude extreme gaussian_noise outlier (~0 accuracy)
    # Show the range where most corruptions lie
    p95_drop = df_robust["robustness_drop_top1"].quantile(0.95)
    ax2.set_xlim(-0.02, min(p95_drop * 1.15, 0.55))
    _xlabel(ax2, "Robustness Drop (Top-1)")
    ax2.set_ylabel("")
    _title(ax2, "Drop Distribution by Corruption Type", size=12)

    cat_patches = [mpatches.Patch(color=v, label=k)
                   for k, v in CATEGORY_PALETTE.items() if k != "Other"]
    ax2.legend(handles=cat_patches, fontsize=7.5, loc="lower right",
               title="Category", title_fontsize=8.5)

    # ── Panel 3: Per-severity box ─────────────────────────────────────────
    ax3 = axes[2]
    severities = sorted(df_robust["severity"].unique())

    for i, sev in enumerate(severities):
        sub = df_robust[df_robust["severity"] == sev]["robustness_drop_top1"].dropna()
        bp  = ax3.boxplot(sub, positions=[i], vert=True,
                          notch=False, patch_artist=True,
                          widths=0.55,
                          boxprops=dict(facecolor=CMAP_SEVERITY(i / max(len(severities)-1, 1)),
                                        alpha=0.7, linewidth=0.7),
                          medianprops=dict(color="white", lw=2),
                          whiskerprops=dict(lw=0.9),
                          capprops=dict(lw=0.9),
                          flierprops=dict(marker=".", ms=3, alpha=0.5,
                                          markerfacecolor=P["coral"]))
        ax3.text(i, sub.mean(), f"μ\n{sub.mean():.3f}",
                 ha="center", va="bottom", fontsize=7,
                 color=TC_MID, fontweight="bold")

    ax3.set_xticks(range(len(severities)))
    ax3.set_xticklabels([f"Sev {s}" for s in severities], fontsize=9)
    _xlabel(ax3, "Severity Level")
    _ylabel(ax3, "Robustness Drop")
    _title(ax3, "Drop\nby Severity", size=11)

    fig.suptitle(
        "Robustness Drop Analysis  ·  Overall Distribution  ·  "
        "Per Corruption  ·  Per Severity",
        fontsize=14, fontweight="bold", color=TC_DARK, y=1.01)
    _watermark(fig)
    _save(fig, os.path.join(save_dir, "resilience_score_distribution.png"))


# ═══════════════════════════════════════════════════════════════════════════
# 10. CORRUPTION CATEGORY SUMMARY
# ═══════════════════════════════════════════════════════════════════════════

def plot_corruption_category_summary(df_robust, save_dir):
    """
    Bar chart: avg drop per category + SEM error bars.

    Enhancements:
      • Individual data points overlaid (strip)
      • Secondary metric bar: mean clean accuracy
      • Rank labels on bars
      • Inter-category significance bracket (Δ annotation)
      • Count annotation (n corruptions per category)
    """
    df = df_robust.copy()
    df["category"] = df["corruption"].map(
        lambda c: CORRUPTION_CATEGORIES.get(c, "Other"))

    cat_stats = (df.groupby("category")["robustness_drop_top1"]
                 .agg(["mean", "std", "count"]).reset_index()
                 .sort_values("mean", ascending=False))
    cat_stats["sem"] = cat_stats["std"] / np.sqrt(cat_stats["count"].clip(lower=1))
    cat_stats["n_corr"] = (df.groupby("category")["corruption"]
                           .nunique().reindex(cat_stats["category"]).values)

    colors = [CATEGORY_PALETTE.get(c, P["slate"]) for c in cat_stats["category"]]
    x      = np.arange(len(cat_stats))

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 8.5),
                                   gridspec_kw={"height_ratios": [3, 1]},
                                   sharex=True)
    _apply_theme(fig, [ax, ax2])

    # Main bars + error bars
    bars = ax.bar(x, cat_stats["mean"],
                  yerr=cat_stats["sem"], capsize=7,
                  color=colors, edgecolor="none", zorder=3, width=0.55,
                  error_kw=dict(elinewidth=1.5, ecolor=TC_MID, capthick=1.5))

    # Rank badges
    for i, bar in enumerate(bars):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + cat_stats["sem"].iloc[i] + 0.003,
                f"#{i+1}\n{cat_stats['mean'].iloc[i]:.4f}",
                ha="center", va="bottom",
                fontsize=9, fontweight="bold", color=TC_DARK)
        # n_corr annotation inside bar
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() / 2,
                f"n={int(cat_stats['n_corr'].iloc[i])} types\n"
                f"±SEM {cat_stats['sem'].iloc[i]:.4f}",
                ha="center", va="center",
                fontsize=7.5, color="white", fontweight="bold")

    # Jittered individual data points — tight jitter to stay within bar width
    for i, (_, row) in enumerate(cat_stats.iterrows()):
        cat_data = df[df["category"] == row["category"]]["robustness_drop_top1"]
        jitter   = np.random.normal(0, 0.025, size=len(cat_data))
        ax.scatter(i + jitter, cat_data,
                   color=colors[i], alpha=0.40, s=14,
                   edgecolors="white", linewidths=0.3, zorder=4)

    # Δ bracket between best and worst category
    y_bracket = cat_stats["mean"].max() + cat_stats["sem"].max() + 0.020
    delta      = cat_stats["mean"].max() - cat_stats["mean"].min()
    ax.annotate("",
        xy=(x[-1], y_bracket), xytext=(x[0], y_bracket),
        arrowprops=dict(arrowstyle="<->", color=TC_DARK, lw=1.2))
    ax.text((x[0] + x[-1]) / 2, y_bracket + 0.006,
            f"Max spread Δ = {delta:.4f}",
            ha="center", va="bottom", fontsize=9, color=TC_DARK)

    ax.set_ylim(0, y_bracket + 0.038)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    _ylabel(ax, "Avg Robustness Drop (Top-1) ± SEM")
    _title(ax, "Robustness Drop by Corruption Category", size=13)

    _stat_box(ax, [
        f"  n categories : {len(cat_stats)}",
        f"  Mean (all)   : {df['robustness_drop_top1'].mean():.4f}",
        f"  Std  (all)   : {df['robustness_drop_top1'].std():.4f}",
        f"  Max spread Δ : {delta:.4f}",
    ])

    # Secondary: count of observations per category
    n_obs = df.groupby("category")["robustness_drop_top1"].count().reindex(
        cat_stats["category"]).values
    ax2.bar(x, n_obs, color=colors, alpha=0.55,
            edgecolor="none", width=0.55, zorder=3)
    for i, v in enumerate(n_obs):
        ax2.text(i, v + 2, str(v), ha="center", va="bottom",
                 fontsize=8.5, color=TC_MID)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cat_stats["category"].tolist(), fontsize=10)
    _ylabel(ax2, "# Observations")
    ax2.set_ylim(0, max(n_obs) * 1.3)
    ax2.set_title("Observation count per category", fontsize=9, pad=4,
                  color=TC_DARK)

    _watermark(fig)
    _save(fig, os.path.join(save_dir, "corruption_category_summary.png"))


# ═══════════════════════════════════════════════════════════════════════════
# 11. PER-PROMPT SEVERITY LINES  (small multiples)
# ═══════════════════════════════════════════════════════════════════════════

def plot_per_prompt_severity_lines(df_robust, save_dir):
    """
    Small-multiple grid: one panel per prompt, all corruptions overlaid.

    Enhancements:
      • Colour-coded by corruption category
      • Clean baseline dashed line per panel
      • Mean across corruptions (thick black line)
      • Min / Max envelope shaded
      • Subtitle with mean drop + rank
      • Shared Y axis for direct comparison
    """
    prompts     = df_robust["prompt"].unique()
    corruptions = [c for c in df_robust["corruption"].unique() if c != "linear_probe"]
    severities  = sorted(df_robust["severity"].unique())
    n           = len(prompts)
    ncols       = min(3, n)
    nrows       = int(np.ceil(n / ncols))
    baseline    = df_robust["clean_top1"].mean()
    palette     = {c: _cat_color(c) for c in corruptions}

    # Sort prompts by mean drop (most resilient first)
    pr_sorted = (df_robust.groupby("prompt")["robustness_drop_top1"]
                 .mean().sort_values().index.tolist())

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 5.8, nrows * 4.2),
                             sharey=False, sharex=True)  # independent Y per panel
    fig.patch.set_facecolor(BG_FIG)
    axes_flat = np.array(axes).flatten()

    for rank, (ax, prompt) in enumerate(zip(axes_flat, pr_sorted), start=1):
        ax.set_facecolor(BG_AX)
        _spine(ax)
        ax.grid(color="#E4E8F0", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)

        sub_p = df_robust[df_robust["prompt"] == prompt]
        all_acc = []

        for corr in corruptions:
            sub = (sub_p[sub_p["corruption"] == corr]
                   .groupby("severity")["corrupted_top1"].mean())
            if sub.empty:
                continue
            ax.plot(sub.index, sub.values,
                    marker="o", ms=4, lw=1.6,
                    color=palette.get(corr, P["slate"]), alpha=0.80,
                    label=corr.replace("_", " ").title())
            all_acc.append(sub.values)

        # Mean line across corruptions
        if all_acc:
            sev_arr   = np.array(severities)
            # Interpolate each to same severity grid before mean
            agg = np.array([a for a in all_acc if len(a) == len(severities)])
            if len(agg):
                mean_line = agg.mean(axis=0)
                ax.plot(severities, mean_line, lw=2.8, color="#222",
                        ls="-", alpha=0.85, label="Mean", zorder=5)
                # Envelope shading
                ax.fill_between(severities, agg.min(axis=0), agg.max(axis=0),
                                alpha=0.06, color=P["slate"])

        # Bug 3.1 fix: use this prompt's own clean baseline, not the global mean.
        # Each panel shows one specific prompt so its reference line must reflect
        # that prompt's actual clean accuracy, not an average across all prompts.
        prompt_baseline = sub_p["clean_top1"].mean()

        # Baseline
        ax.axhline(prompt_baseline, ls="--", lw=0.9, color=P["coral"], alpha=0.8,
                   zorder=4)
        ax.text(severities[0], prompt_baseline + 0.015,
                f"Clean\n{prompt_baseline:.3f}", fontsize=6.5,
                color=P["coral"], alpha=0.85, va="bottom")

        mean_drop = sub_p["robustness_drop_top1"].mean()
        ax.set_title(
            f"#{rank:02d}  {_short(prompt, 28)}\n"
            f"μ drop = {mean_drop:.4f}",
            fontsize=8.5, fontweight="bold", color=TC_DARK, pad=6)
        ax.set_xticks(severities)
        ax.set_xticklabels([f"Sev {s}" for s in severities], fontsize=7.5)
        # Smart Y limits: from floor of non-extreme corruptions to just above baseline
        # Use 5th percentile of corrupted_top1 as floor (excludes extreme outliers like gaussian_noise)
        sub_nonzero = sub_p[sub_p["corrupted_top1"] > 0.05]["corrupted_top1"]
        y_floor = sub_nonzero.quantile(0.05) - 0.05 if not sub_nonzero.empty else 0.0
        ax.set_ylim(max(0, y_floor), min(1.05, prompt_baseline + 0.08))
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
        _ylabel(ax, "Top-1 Acc (%)", size=8.5)

    # Hide unused axes
    for ax in axes_flat[len(pr_sorted):]:
        ax.set_visible(False)

    # Shared legend at bottom
    handles = [mpatches.Patch(color=palette.get(c, P["slate"]),
                              label=c.replace("_", " ").title())
               for c in corruptions]
    handles += [plt.Line2D([0], [0], color="#222", lw=2.5, label="Mean (all corruptions)"),
                plt.Line2D([0], [0], color=P["coral"], ls="--", lw=1.1, label="Clean baseline"),
                mpatches.Patch(color=P["slate"], alpha=0.12, label="Min–Max envelope")]
    fig.legend(handles=handles, loc="lower center",
               ncol=min(6, len(handles)), fontsize=8,
               title="Corruption type", title_fontsize=9,
               bbox_to_anchor=(0.5, -0.022),
               framealpha=0.93)

    fig.suptitle(
        "Per-Prompt Accuracy vs Severity  ·  All Corruptions  "
        "·  Sorted by resilience (rank #1 = most robust)",
        fontsize=14, fontweight="bold", color=TC_DARK, y=1.005)
    _watermark(fig)
    _save(fig, os.path.join(save_dir, "per_prompt_severity_lines.png"))


# ═══════════════════════════════════════════════════════════════════════════
# 12. CONFUSION MATRIX (utility – called on demand)
# ═══════════════════════════════════════════════════════════════════════════

def generate_confusion_matrix(predictions, true_labels, classes, save_path,
                               n_classes=20):
    """
    Side-by-side raw count + row-normalised confusion matrix.
    Top-k most confused class pairs annotated in caption.
    """
    predictions = np.array(predictions)
    true_labels = np.array(true_labels)
    # predictions may arrive as 2D (N, n_classes) ranked indices from argsort;
    # extract top-1 column so mask comparison works correctly
    if predictions.ndim == 2:
        predictions = predictions[:, 0]
    mask    = (true_labels < n_classes) & (predictions < n_classes)
    cm      = confusion_matrix(true_labels[mask], predictions[mask],
                               labels=list(range(n_classes)))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    cmap_cnt  = LinearSegmentedColormap.from_list(
        "count_cm", ["#F4F6FB", "#A8C5F5", P["blue"]])
    cmap_norm = LinearSegmentedColormap.from_list(
        "norm_cm",  ["#F4F6FB", "#F5C5B0", P["coral"]])

    fig, axes = plt.subplots(1, 2, figsize=(24, 9.5))
    fig.patch.set_facecolor(BG_FIG)

    for ax, data, title, fmt, cmap in zip(
            axes,
            [cm, cm_norm],
            [f"Confusion Matrix  ·  Raw Counts  (top {n_classes} classes)",
             f"Confusion Matrix  ·  Row-Normalised  (top {n_classes} classes)"],
            ["d", ".2f"],
            [cmap_cnt, cmap_norm]):
        sns.heatmap(data, annot=True, fmt=fmt,
                    xticklabels=classes[:n_classes],
                    yticklabels=classes[:n_classes],
                    cmap=cmap, linewidths=0.3, linecolor="#EEF0F5",
                    ax=ax, annot_kws={"size": 7},
                    cbar_kws={"shrink": 0.72, "aspect": 22})
        ax.set_facecolor(BG_AX)
        ax.set_title(title, fontsize=13, fontweight="bold",
                     color=TC_DARK, pad=12)
        ax.set_xlabel("Predicted Class", fontsize=10.5, color=TC_MID, labelpad=7)
        ax.set_ylabel("True Class",      fontsize=10.5, color=TC_MID, labelpad=7)
        ax.tick_params(axis="x", rotation=45, labelsize=7.5, labelcolor=TC_MID)
        ax.tick_params(axis="y", rotation=0,  labelsize=7.5, labelcolor=TC_MID)

    _watermark(fig)
    plt.tight_layout()
    fig.savefig(save_path, dpi=DPI, bbox_inches="tight", facecolor=BG_FIG)
    plt.close(fig)
    print(f"  ✔  {os.path.basename(save_path)}")


# ═══════════════════════════════════════════════════════════════════════════
# 13. COMPREHENSIVE WRAPPER  (backward-compat)
# ═══════════════════════════════════════════════════════════════════════════

def plot_comprehensive_results(df_clean, df_robust, save_dir):
    """Backward-compatible wrapper — regenerates core plots."""
    plot_prompt_performance(df_clean, save_dir)
    if not df_robust.empty:
        plot_corruption_severity_curves(df_robust, save_dir)
        plot_prompt_corruption_heatmap(df_robust, save_dir)


# ═══════════════════════════════════════════════════════════════════════════
# 14. MASTER RUNNER
# ═══════════════════════════════════════════════════════════════════════════

def run_all_visualizations(df_clean, df_robust, save_dir, classes=None):
    """
    Execute the full visualization suite in order.

    Args:
        df_clean  (pd.DataFrame): clean evaluation results
        df_robust (pd.DataFrame): robustness results (may be empty)
        save_dir  (str): directory to save all PNGs
        classes   (list): List of class names for confusion matrix

    Returns:
        pd.Series: prompt resilience ranking (ascending robustness drop),
                   or empty Series if no robustness data.
    """
    os.makedirs(save_dir, exist_ok=True)
    print("\n📊  Generating publication-quality visualizations …\n")

    # Seed for reproducible jitter
    np.random.seed(42)

    # ── Clean-data plots ──────────────────────────────────────────────────
    plot_prompt_performance(df_clean, save_dir)
    plot_top1_vs_top5(df_clean, save_dir)

    prompt_resilience = pd.Series(dtype=float)

    if df_robust is None or df_robust.empty:
        print("  ⚠  No robustness data – skipping robustness plots.")
        return prompt_resilience

    # ── Robustness plots ──────────────────────────────────────────────────
    prompt_resilience = plot_prompt_resilience(df_robust, save_dir)
    plot_corruption_severity_curves(df_robust, save_dir)
    plot_prompt_corruption_heatmap(df_robust, save_dir)
    plot_clean_vs_corrupted_scatter(df_robust, save_dir)
    plot_severity_grouped_bars(df_robust, save_dir)
    plot_resilience_score_distribution(df_robust, save_dir)
    plot_corruption_category_summary(df_robust, save_dir)
    plot_per_prompt_severity_lines(df_robust, save_dir)
    plot_corruption_category_robustness(df_robust, save_dir)   # Spider/radar — research relevant

    if classes is not None and "predictions" in df_clean.columns:
        best_idx  = df_clean["top1"].idxmax()
        best_row  = df_clean.iloc[best_idx]
        preds     = np.array(best_row["predictions"])
        # predictions is (N, n_classes) ranked indices from argsort;
        # confusion matrix only needs the top-1 column
        if preds.ndim == 2:
            preds = preds[:, 0]
        generate_confusion_matrix(
            preds, np.array(best_row["true_labels"]),
            classes, os.path.join(save_dir, "confusion_matrix.png"))
        
    # FIX 3: CLIP vs linear probe dedicated comparison
    # (df_robust must contain rows where prompt == 'linear_probe')
    if "linear_probe" in df_robust["prompt"].unique():
        plot_clip_vs_probe_comparison(
            df_robust,
            os.path.join(save_dir, "clip_vs_probe_comparison.png"))
        plot_clip_probe_slope_chart(
            df_robust,
            os.path.join(save_dir, "clip_vs_probe_comparison.png"))
    else:
        print("  ⚠  No linear_probe rows in df_robust — skipping CLIP vs linear probe plots.")

    print(f"\n✅  All visualizations saved to '{save_dir}'\n")
    return prompt_resilience