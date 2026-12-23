"""
clip_probe_visualization.py
===========================
CLIP vs Linear Probe comparison figures.

Run on its own:
    python visualization/clip_probe_visualization.py

Reads:  robustness_results.csv  (from RESULTS_DIR)
Writes: clip_vs_probe_comparison.png  (to RESULTS_DIR)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, Normalize
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────
RESULTS_DIR  = "results_zero_shot_research"
INPUT_CSV    = os.path.join(RESULTS_DIR, "robustness_results.csv")
OUTPUT_FILE  = os.path.join(RESULTS_DIR, "clip_vs_probe_comparison.png")

# ── Design tokens ─────────────────────────────────────────────────────────
BG_FIG   = "#FAFBFD"
BG_AX    = "#FFFFFF"
TC_DARK  = "#1A1A2E"
TC_MID   = "#3A3A5C"
TC_LIGHT = "#7A7A9A"
SPINE_C  = "#C8CDD8"

C_CLIP   = "#3A6FD8"   # blue  — CLIP zero-shot
C_PROBE  = "#E05A3A"   # coral — linear probe
C_WIN    = "#2D9B5A"   # green — winner highlight

CORRUPTION_CATEGORIES = {
    # Custom albumentations suite
    "gaussian_blur":     "Blur",
    "motion_blur":       "Blur",
    "gaussian_noise":    "Noise",
    "salt_pepper_noise": "Noise",
    "random_occlusion":  "Occlusion",
    "cutout":            "Occlusion",
    "brightness":        "Lighting",
    "contrast":          "Lighting",
    "jpeg":              "Compression",
    # CIFAR-100-C (names not already listed above)
    "shot_noise":        "Noise",
    "impulse_noise":     "Noise",
    "speckle_noise":     "Noise",
    "defocus_blur":      "Blur",
    "glass_blur":        "Blur",
    "zoom_blur":         "Blur",
    "snow":              "Weather",
    "frost":             "Weather",
    "fog":               "Weather",
    "spatter":           "Weather",
    "saturate":          "Lighting",
    "elastic_transform": "Digital",
    "pixelate":          "Digital",
    "jpeg_compression":  "Compression",
}
CATEGORY_ORDER = ["Blur", "Noise", "Occlusion", "Weather", "Lighting", "Digital", "Compression"]


def _categories_present(corruptions):
    """Categories that occur among ``corruptions``, in a fixed display order."""
    present = {CORRUPTION_CATEGORIES.get(c, "Other") for c in corruptions}
    ordered = [c for c in CATEGORY_ORDER if c in present]
    return ordered + (["Other"] if "Other" in present else [])
CATEGORY_PALETTE = {
    "Blur":        "#3A6FD8",
    "Noise":       "#E05A3A",
    "Occlusion":   "#6E4BD9",
    "Lighting":    "#E8940A",
    "Compression": "#1A9E8F",
    "Weather":     "#2D9B5A",
    "Digital":     "#C43E82",
    "Other":       "#5A6880",
}

# Shown in figure titles; set per model by run_all_visualizations()
MODEL_LABEL = "CLIP"

plt.rcParams.update({
    "figure.facecolor":    BG_FIG,
    "axes.facecolor":      BG_AX,
    "axes.spines.top":     False,
    "axes.spines.right":   False,
    "axes.grid":           True,
    "grid.color":          "#E4E8F0",
    "grid.linewidth":      0.55,
    "axes.axisbelow":      True,
    "font.family":         "DejaVu Sans",
    "font.size":           10,
    "axes.titlesize":      13,
    "axes.titleweight":    "bold",
    "axes.titlecolor":     TC_DARK,
    "axes.labelcolor":     TC_MID,
    "xtick.labelsize":     8.5,
    "ytick.labelsize":     8.5,
    "legend.fontsize":     8.5,
    "legend.framealpha":   0.92,
    "savefig.dpi":         180,
    "savefig.bbox":        "tight",
    "savefig.facecolor":   BG_FIG,
})


# ═══════════════════════════════════════════════════════════════════════════
# helpers
# ═══════════════════════════════════════════════════════════════════════════

def _spine(ax):
    for s in ("left", "bottom"):
        ax.spines[s].set_color(SPINE_C)
        ax.spines[s].set_linewidth(0.8)


def _stat_box(ax, lines, x=0.98, y=0.98, ha="right", va="top", fs=7.8):
    ax.text(x, y, "\n".join(lines), transform=ax.transAxes,
            ha=ha, va=va, fontsize=fs, color=TC_MID,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#F4F6FC",
                      edgecolor=SPINE_C, alpha=0.9, linewidth=0.7),
            linespacing=1.55, family="monospace")


def _watermark(fig):
    fig.text(0.995, 0.006, "CLIP Zero-Shot Robustness Study",
             ha="right", va="bottom", fontsize=7,
             color="#B8BDCC", style="italic")


def _save(fig, path):
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  ✔  Saved: {os.path.basename(path)}")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN: 4-panel comparison figure
# ═══════════════════════════════════════════════════════════════════════════

def plot_clip_vs_probe_comparison(df_robust, save_path):
    """
    4-panel comprehensive CLIP zero-shot vs Linear Probe comparison.

    Panel A (top-left):  Clean accuracy — prompt distribution vs probe baseline
    Panel B (top-right): Average robustness drop per corruption category
    Panel C (bottom-left): Per-corruption corrupted accuracy (best CLIP prompt vs probe),
                           grouped by severity
    Panel D (bottom-right): Resilience ranking — all 13 prompts + probe, sorted by avg drop
    """
    clip_df  = df_robust[df_robust["prompt"] != "linear_probe"].copy()
    probe_df = df_robust[df_robust["prompt"] == "linear_probe"].copy()

    # Augment with category
    clip_df["category"]  = clip_df["corruption"].map(lambda c: CORRUPTION_CATEGORIES.get(c, "Other"))
    probe_df["category"] = probe_df["corruption"].map(lambda c: CORRUPTION_CATEGORIES.get(c, "Other"))

    # Pre-compute key aggregates
    probe_clean   = probe_df["clean_top1"].mean()
    prompt_clean  = clip_df.groupby("prompt")["clean_top1"].mean().sort_values(ascending=False)
    resilience    = clip_df.groupby("prompt")["robustness_drop_top1"].mean().sort_values()
    probe_avg_drop = probe_df["robustness_drop_top1"].mean()

    # Panel C uses ONE prompt, the best on clean images. Taking the best of 13 separately
    # in every cell would hand CLIP an advantage the probe does not get.
    clip_best = (clip_df[clip_df["prompt"] == prompt_clean.index[0]]
                 .groupby(["corruption", "severity"])["corrupted_top1"]
                 .mean().reset_index().rename(columns={"corrupted_top1": "clip_best"}))
    probe_sev = (probe_df.groupby(["corruption", "severity"])["corrupted_top1"]
                 .mean().reset_index().rename(columns={"corrupted_top1": "probe_acc"}))
    panel_c_data = clip_best.merge(probe_sev, on=["corruption", "severity"])

    severities  = sorted(df_robust["severity"].unique())
    corruptions = sorted(df_robust["corruption"].unique(),
                         key=lambda c: (CORRUPTION_CATEGORIES.get(c, "Z"), c))

    # ── Figure layout ─────────────────────────────────────────────────────
    fig = plt.figure(figsize=(22, 16))
    fig.patch.set_facecolor(BG_FIG)
    gs = gridspec.GridSpec(2, 2, figure=fig,
                           hspace=0.38, wspace=0.30,
                           left=0.07, right=0.97,
                           top=0.91, bottom=0.07)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    for ax in [ax_a, ax_b, ax_c, ax_d]:
        ax.set_facecolor(BG_AX)
        _spine(ax)

    # ── PANEL A: Clean accuracy — prompt spread vs probe ──────────────────
    ax = ax_a
    n  = len(prompt_clean)
    y  = np.arange(n)

    # Colour: gradient blue for CLIP prompts
    norm_v = (prompt_clean.values - prompt_clean.min()) / max(
        prompt_clean.max() - prompt_clean.min(), 1e-9)
    cmap_c = LinearSegmentedColormap.from_list("clean", ["#A8C5F5", C_CLIP])
    bar_colors = [cmap_c(v) for v in norm_v]

    bars = ax.barh(y, prompt_clean.values, 0.52,
                   color=bar_colors, edgecolor="none", zorder=3)

    # Value labels
    for i, v in enumerate(prompt_clean.values):
        ax.text(v + 0.002, y[i], f"{v:.4f}",
                va="center", ha="left", fontsize=8, color=TC_MID, fontweight="bold")

    # Probe line
    ax.axvline(probe_clean, color=C_PROBE, lw=2.2, ls="--", zorder=5,
               label=f"Linear probe  ({probe_clean:.4f})")
    ax.axvspan(min(prompt_clean.max(), probe_clean),
               max(prompt_clean.max(), probe_clean),
               color=C_PROBE, alpha=0.07, zorder=0)
    ax.text(probe_clean + 0.001, n - 0.3,
            f"Probe\n{probe_clean:.4f}", fontsize=8.5,
            color=C_PROBE, fontweight="bold", va="top")

    # Mean CLIP line
    mean_c = prompt_clean.mean()
    ax.axvline(mean_c, color=C_CLIP, lw=1.2, ls=":", alpha=0.7,
               label=f"CLIP mean  ({mean_c:.4f})")

    # Δ annotation: gap between probe and best CLIP
    delta = probe_clean - prompt_clean.max()
    ax.annotate("",
        xy=(probe_clean, n // 2),
        xytext=(prompt_clean.max(), n // 2),
        arrowprops=dict(arrowstyle="<->", color=TC_MID, lw=1.3))
    ax.text((probe_clean + prompt_clean.max()) / 2, n // 2 + 0.4,
            f"Δ = {delta:+.4f}", ha="center", fontsize=8.5,
            color=TC_MID, fontweight="bold")

    ax.set_yticks(y)
    short_labels = [f"#{i+1:02d}  {p[:34]}{'…' if len(p)>34 else ''}"
                    for i, p in enumerate(prompt_clean.index)]
    ax.set_yticklabels(short_labels, fontsize=8, color=TC_MID)
    ax.set_xlim(0, probe_clean * 1.6)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("Clean Top-1 Accuracy (%)", fontsize=10, color=TC_MID)
    ax.set_title("Panel A — Clean Accuracy: CLIP Prompts vs Linear Probe", pad=10)
    ax.legend(loc="center right", fontsize=8.5)
    _stat_box(ax, [
        f"  Probe clean    : {probe_clean:.4f}",
        f"  Best CLIP      : {prompt_clean.max():.4f}",
        f"  Mean CLIP      : {mean_c:.4f}",
        f"  Probe advantage: {delta:+.4f}",
    ], x=0.98, y=0.02, ha="right", va="bottom")

    # ── PANEL B: Robustness drop by corruption category ───────────────────
    ax = ax_b
    categories = _categories_present(df_robust["corruption"].unique())
    clip_cat  = [clip_df[clip_df["category"]==cat]["robustness_drop_top1"].mean()
                 for cat in categories]
    probe_cat = [probe_df[probe_df["category"]==cat]["robustness_drop_top1"].mean()
                 for cat in categories]

    x  = np.arange(len(categories))
    bw = 0.32

    bars_c = ax.bar(x - bw/2, clip_cat,  bw, label="CLIP (mean all prompts)",
                    color=C_CLIP, edgecolor="none", alpha=0.88, zorder=3)
    bars_p = ax.bar(x + bw/2, probe_cat, bw, label="Linear Probe",
                    color=C_PROBE, edgecolor="none", alpha=0.88, zorder=3)

    # Winner crown + delta annotation
    for i, (cv, pv) in enumerate(zip(clip_cat, probe_cat)):
        winner = "CLIP" if cv < pv else "PROBE"
        delta  = abs(cv - pv)
        top_y  = max(cv, pv) + 0.008
        color  = C_CLIP if winner == "CLIP" else C_PROBE
        ax.text(x[i], top_y, f"{'★' if winner=='CLIP' else '●'} {winner}\nΔ={delta:.4f}",
                ha="center", va="bottom", fontsize=7.5,
                color=color, fontweight="bold")

    # Category background strips
    for i, cat in enumerate(categories):
        ax.axvspan(x[i] - 0.5, x[i] + 0.5,
                   color=CATEGORY_PALETTE.get(cat, "#CCC"), alpha=0.04, zorder=0)

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10, fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    ax.set_ylabel("Avg Robustness Drop (Top-1)", fontsize=10, color=TC_MID)
    ax.set_title("Panel B — Robustness Drop by Corruption Category", pad=10)
    ax.legend(fontsize=9, loc="upper right")
    ax.set_ylim(0, max(max(clip_cat), max(probe_cat)) * 1.8)

    _clip_wins  = [c for c, cv, pv in zip(categories, clip_cat, probe_cat) if cv < pv]
    _probe_wins = [c for c, cv, pv in zip(categories, clip_cat, probe_cat) if pv <= cv]
    _stat_box(ax, [
        "  ★ = winner (lower drop)",
        f"  CLIP wins  : {', '.join(_clip_wins) or 'none'}",
        f"  Probe wins : {', '.join(_probe_wins) or 'none'}",
        f"  Overall CLIP avg drop : {clip_df['robustness_drop_top1'].mean():.4f}",
        f"  Overall Probe avg drop: {probe_df['robustness_drop_top1'].mean():.4f}",
    ], x=0.02, y=0.98, ha="left")

    # ── PANEL C: Per-corruption accuracy grouped by severity ──────────────
    ax = ax_c

    n_corr = len(corruptions)
    n_sev  = len(severities)
    sev_colors = ["#A8C5F5", "#3A6FD8", "#102060"]
    x      = np.arange(n_corr)
    grp_w  = 0.80
    bar_w  = grp_w / (n_sev * 2 + 1)

    for si, sev in enumerate(severities):
        for mi, (model_key, color, marker_prefix) in enumerate([
                ("clip_best", C_CLIP, "▣"),
                ("probe_acc", C_PROBE, "◉")]):

            offset = (si * 2 + mi - (n_sev * 2) / 2 + 0.5) * bar_w
            vals   = []
            for corr in corruptions:
                row = panel_c_data[(panel_c_data["corruption"] == corr) &
                                   (panel_c_data["severity"] == sev)]
                vals.append(row[model_key].values[0] if len(row) else np.nan)

            label = (f"{'CLIP best' if model_key=='clip_best' else 'Probe'} sev{sev}"
                     if mi == 0 else f"Probe sev{sev}")
            alpha = 0.45 + 0.5 * si / max(1, n_sev - 1)

            ax.bar(x + offset, vals, bar_w * 0.88,
                   color=color, alpha=alpha, edgecolor="none", zorder=3,
                   label=f"{'CLIP' if model_key=='clip_best' else 'Probe'} sev{sev}")

    # Clean baseline
    probe_clean_line = probe_df["clean_top1"].mean()
    ax.axhline(probe_clean_line, color="#999", lw=1.3, ls="--",
               alpha=0.7, label=f"Probe, clean ({probe_clean_line:.3f})")

    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in corruptions],
                       fontsize=7.5, color=TC_MID)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax.set_ylabel("Corrupted Top-1 Accuracy (%)", fontsize=10, color=TC_MID)
    ax.set_title("Panel C — Corrupted Accuracy: Best CLIP Prompt vs Probe (all severities)",
                 pad=10)
    ax.set_ylim(0, probe_clean_line + 0.10)

    # Category colour pills under x-labels
    for i, corr in enumerate(corruptions):
        cat   = CORRUPTION_CATEGORIES.get(corr, "Other")
        color = CATEGORY_PALETTE.get(cat, "#CCC")
        ax.annotate(cat[:3].upper(),
                    xy=(x[i], 0), xycoords="data",
                    xytext=(0, -30), textcoords="offset points",
                    ha="center", va="top", fontsize=6.5,
                    fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.28",
                              facecolor=color, edgecolor="none"),
                    annotation_clip=False)

    # Compact legend
    leg_handles = [
        mpatches.Patch(color=C_CLIP,  alpha=0.9, label="CLIP best prompt"),
        mpatches.Patch(color=C_PROBE, alpha=0.9, label="Linear probe"),
    ] + [
        mpatches.Patch(color=C_CLIP, alpha=0.45 + 0.5 * si / max(1, n_sev - 1),
                       label=f"Sev {sev}")
        for si, sev in enumerate(severities)
    ]
    ax.legend(handles=leg_handles, ncol=3, fontsize=7.5,
              loc="upper center", bbox_to_anchor=(0.5, 1.0),
              framealpha=0.93)

    # ── PANEL D: Resilience ranking — all prompts + probe ─────────────────
    ax = ax_d

    # Build unified ranking: all 13 prompts + probe
    clip_drops = clip_df.groupby("prompt")["robustness_drop_top1"].mean()
    probe_row  = pd.Series({"linear_probe (supervised)": probe_avg_drop})
    all_drops  = pd.concat([clip_drops, probe_row]).sort_values()
    acc_left   = clip_df.groupby("prompt")["corrupted_top1"].mean()
    acc_left["linear_probe (supervised)"] = probe_df["corrupted_top1"].mean()

    n_all   = len(all_drops)
    y_all   = np.arange(n_all)
    is_probe = ["linear_probe" in p for p in all_drops.index]

    colors_d = []
    for i, (p, v) in enumerate(all_drops.items()):
        if "linear_probe" in p:
            colors_d.append(C_PROBE)
        else:
            # gradient blue: most resilient = bright, least = dark
            t = i / max(n_all - 2, 1)
            colors_d.append(LinearSegmentedColormap.from_list(
                "r", ["#A8C5F5", C_CLIP])(t))

    bars_d = ax.barh(y_all, all_drops.values, 0.55,
                     color=colors_d, edgecolor="none", zorder=3)

    # Value labels + resilience score
    for i, (bar, v) in enumerate(zip(bars_d, all_drops.values)):
        ax.text(bar.get_width() + 0.0015, bar.get_y() + bar.get_height() / 2,
                f"{v:.4f}  (accuracy left={acc_left[all_drops.index[i]]:.3f})",
                va="center", ha="left", fontsize=7.8,
                color=TC_MID, fontweight="bold")

    # Probe rank badge
    probe_rank = list(all_drops.index).index("linear_probe (supervised)") + 1
    probe_y    = list(all_drops.index).index("linear_probe (supervised)")
    ax.axhspan(probe_y - 0.4, probe_y + 0.4,
               color=C_PROBE, alpha=0.10, zorder=0)
    ax.text(all_drops.max() * 1.35, probe_y,
            f"◉ Probe rank #{probe_rank}/{n_all}",
            va="center", ha="left", fontsize=8.5,
            color=C_PROBE, fontweight="bold")

    # Reference: percentile lines
    p25 = np.percentile(all_drops.values, 25)
    p75 = np.percentile(all_drops.values, 75)
    ax.axvline(p25, color=C_WIN, lw=1.1, ls=":", alpha=0.8,
               label=f"P25 = {p25:.4f}")
    ax.axvline(p75, color="#E8940A", lw=1.1, ls=":", alpha=0.8,
               label=f"P75 = {p75:.4f}")
    ax.axvspan(0, p25, color=C_WIN, alpha=0.04, zorder=0)
    ax.axvspan(p75, all_drops.max() * 1.5, color="#E05A3A", alpha=0.04, zorder=0)

    ax.set_yticks(y_all)
    rank_labels = []
    for i, p in enumerate(all_drops.index):
        prefix = f"#{i+1:02d}  "
        short  = p[:38] + ("…" if len(p) > 38 else "")
        rank_labels.append(prefix + short)
    ax.set_yticklabels(rank_labels, fontsize=8, color=TC_MID)
    ax.set_xlim(0, all_drops.max() * 1.72)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    ax.set_xlabel("Avg Robustness Drop (Top-1) — lower is better", fontsize=10, color=TC_MID)
    ax.set_title("Panel D — Accuracy Drop Ranking (a small drop is not the same as high accuracy)", pad=10)
    ax.legend(loc="lower right", fontsize=8.5)

    _stat_box(ax, [
        f"  Most resilient  : {all_drops.index[0][:32]}",
        f"    drop={all_drops.iloc[0]:.4f}",
        f"  Linear probe    : rank #{probe_rank}/{n_all}",
        f"    drop={probe_avg_drop:.4f}",
        f"  Least resilient : {all_drops.index[-1][:32]}",
        f"    drop={all_drops.iloc[-1]:.4f}",
        f"  Best–worst gap  : {all_drops.iloc[-1]-all_drops.iloc[0]:.4f}",
    ], x=0.99, y=-0.10, ha="right", va="top")

    # ── Super-title + legend ───────────────────────────────────────────────
    fig.suptitle(
        "CLIP Zero-Shot vs Linear Probe — Comprehensive Comparison\n"
        f"CIFAR-100 · {MODEL_LABEL} · {len(corruptions)} Corruption Types · "
        f"{len(severities)} Severity Levels · {clip_df['prompt'].nunique()} Prompts",
        fontsize=15, fontweight="bold", color=TC_DARK, y=0.975)

    # Global legend strip
    global_handles = [
        mpatches.Patch(color=C_CLIP,  alpha=0.9,
                       label=f"Zero-shot ({MODEL_LABEL}, no fine-tuning)"),
        mpatches.Patch(color=C_PROBE, alpha=0.9,
                       label="Linear probe (logistic reg. on CLIP features, trained on CIFAR-100 train set)"),
        plt.Line2D([0], [0], color="#999", ls="--", lw=1.5,
                   label="Clean baseline"),
        mpatches.Patch(color=C_WIN,  alpha=0.5,
                       label="High resilience zone (P25)"),
        mpatches.Patch(color="#E05A3A", alpha=0.3,
                       label="Low resilience zone (P75+)"),
    ]
    fig.legend(handles=global_handles, loc="lower center",
               ncol=5, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.003),
               framealpha=0.95, edgecolor=SPINE_C)

    _watermark(fig)
    _save(fig, save_path)


# ═══════════════════════════════════════════════════════════════════════════
# ADDITIONAL: Per-corruption slope chart CLIP vs Probe
# ═══════════════════════════════════════════════════════════════════════════

def plot_clip_probe_slope_chart(df_robust, save_path):
    """
    Grid of slope charts (one per corruption), each showing clean→corrupted
    trajectories for CLIP best prompt and linear probe across 3 severities.
    """
    clip_df  = df_robust[df_robust["prompt"] != "linear_probe"]
    probe_df = df_robust[df_robust["prompt"] == "linear_probe"]
    corruptions = sorted(df_robust["corruption"].unique())
    severities  = sorted(df_robust["severity"].unique())
    best_prompt = clip_df.groupby("prompt")["clean_top1"].mean().idxmax()

    cats = CORRUPTION_CATEGORIES

    n_cols = min(5, max(3, int(np.ceil(np.sqrt(len(corruptions))))))
    n_rows = int(np.ceil(len(corruptions) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4.7 * n_rows),
                             sharex=True, squeeze=False)
    fig.patch.set_facecolor(BG_FIG)
    for ax in axes.flatten()[len(corruptions):]:
        ax.set_visible(False)

    for ax, corr in zip(axes.flatten(), corruptions):
        ax.set_facecolor(BG_AX)
        _spine(ax)
        ax.grid(axis="y", color="#E4E8F0", lw=0.5)

        probe_clean = probe_df["clean_top1"].mean()

        # The best prompt on clean images, at each severity
        clip_vals = []
        for sev in severities:
            sub = clip_df[(clip_df["corruption"] == corr) &
                          (clip_df["severity"] == sev)]
            clip_vals.append(sub[sub["prompt"] == best_prompt]["corrupted_top1"].mean())

        # Probe at each severity
        probe_vals = []
        for sev in severities:
            sub = probe_df[(probe_df["corruption"] == corr) &
                           (probe_df["severity"] == sev)]
            probe_vals.append(sub["corrupted_top1"].mean())

        x_pts = np.array(severities)

        # Shade area between curves
        ax.fill_between(x_pts, clip_vals, probe_vals,
                        where=np.array(clip_vals) > np.array(probe_vals),
                        alpha=0.12, color=C_CLIP,
                        label="CLIP advantage")
        ax.fill_between(x_pts, clip_vals, probe_vals,
                        where=np.array(clip_vals) <= np.array(probe_vals),
                        alpha=0.12, color=C_PROBE,
                        label="Probe advantage")

        ax.plot(x_pts, clip_vals, "o-", lw=2.2, ms=7,
                color=C_CLIP, label="CLIP best prompt", zorder=5)
        ax.plot(x_pts, probe_vals, "s--", lw=2.2, ms=7,
                color=C_PROBE, label="Linear probe", zorder=5)

        ax.axhline(probe_clean, color="#999", lw=1.0, ls=":",
                   alpha=0.6, label=f"Probe, clean ({probe_clean:.3f})")

        # Who wins at sev 5?
        winner = "CLIP" if clip_vals[-1] > probe_vals[-1] else "Probe"
        w_color = C_CLIP if winner == "CLIP" else C_PROBE
        ax.text(0.98, 0.96, f"Sev{severities[-1]} winner:\n{winner}",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=8, color=w_color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_FIG,
                          edgecolor=w_color, alpha=0.9))

        # Value annotations at sev 5
        ax.text(severities[-1] + 0.05, clip_vals[-1],
                f"{clip_vals[-1]:.3f}", va="center", fontsize=7.5,
                color=C_CLIP, fontweight="bold")
        ax.text(severities[-1] + 0.05, probe_vals[-1],
                f"{probe_vals[-1]:.3f}", va="center", fontsize=7.5,
                color=C_PROBE, fontweight="bold")

        cat   = cats.get(corr, "Other")
        color = CATEGORY_PALETTE.get(cat, "#CCC")
        ax.set_title(f"{corr.replace('_',' ').title()}  [{cat}]",
                     fontsize=10, fontweight="bold", color=TC_DARK, pad=6)
        ax.set_xticks(severities)
        ax.set_xticklabels([f"Sev {s}" for s in severities], fontsize=8)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
        ax.set_ylim(max(0, min(min(clip_vals), min(probe_vals)) - 0.05),
                    probe_clean + 0.05)

        # Category strip
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.spines["left"].set_visible(True)
        ax.spines["left"].set_color(color)
        ax.spines["left"].set_linewidth(3)

    # Shared legend
    handles = [
        plt.Line2D([0],[0], color=C_CLIP,  marker="o", lw=2, ms=7,
                   label="CLIP zero-shot (best prompt)"),
        plt.Line2D([0],[0], color=C_PROBE, marker="s", lw=2, ms=7, ls="--",
                   label="Linear probe"),
        plt.Line2D([0],[0], color="#999", lw=1, ls=":",
                   label="Clean baseline"),
        mpatches.Patch(color=C_CLIP,  alpha=0.2, label="CLIP advantage zone"),
        mpatches.Patch(color=C_PROBE, alpha=0.2, label="Probe advantage zone"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5,
               fontsize=9, bbox_to_anchor=(0.5, 0.003),
               title="Model",  title_fontsize=10, framealpha=0.95)

    fig.suptitle(
        "CLIP Zero-Shot vs Linear Probe — Per-Corruption Severity Trajectories\n"
        f"Each panel: accuracy at Severity {' / '.join(str(s) for s in severities)}  ·  Shaded = advantage zone",
        fontsize=14, fontweight="bold", color=TC_DARK, y=0.985)

    _watermark(fig)
    slope_path = save_path.replace(".png", "_slopes.png")
    plt.tight_layout(rect=[0, 0.05, 1, 0.97])
    fig.savefig(slope_path, dpi=180, bbox_inches="tight", facecolor=BG_FIG)
    plt.close(fig)
    print(f"  ✔  Saved: {os.path.basename(slope_path)}")


# ═══════════════════════════════════════════════════════════════════════════
# SAVE BASELINES
# ═══════════════════════════════════════════════════════════════════════════

def save_baselines(df_robust, results_dir):
    """
    Persist the two missing CSVs:
      1. clean_baseline_cache.csv  — clean top1/top5 per CLIP prompt
      2. probe_clean_performance.csv — linear probe clean accuracy
    """
    clip_df  = df_robust[df_robust["prompt"] != "linear_probe"]
    probe_df = df_robust[df_robust["prompt"] == "linear_probe"]

    # 1. CLIP clean baseline cache
    clean_baseline = (clip_df.groupby("prompt")[["clean_top1", "clean_top5"]]
                      .mean().reset_index()
                      .rename(columns={"clean_top1": "top1", "clean_top5": "top5"})
                      .sort_values("top1", ascending=False))
    p1 = os.path.join(results_dir, "clean_baseline_cache.csv")
    clean_baseline.to_csv(p1, index=False)
    print(f"  ✔  Saved: clean_baseline_cache.csv  ({len(clean_baseline)} rows)")

    # 2. Linear probe clean performance
    probe_clean = {
        "model":              "linear_probe",
        "top1":               round(probe_df["clean_top1"].mean(), 6),
        "top5":               None,
        "note":               f"Logistic regression on {MODEL_LABEL} features, trained on CIFAR-100 train set"
    }
    p2 = os.path.join(results_dir, "probe_clean_performance.csv")
    pd.DataFrame([probe_clean]).to_csv(p2, index=False)
    print(f"  ✔  Saved: probe_clean_performance.csv")

    # 3. Unified comparison summary
    probe_avg_drop = probe_df["robustness_drop_top1"].mean()
    clip_avg_drop  = clip_df.groupby("prompt")["robustness_drop_top1"].mean()
    cats = CORRUPTION_CATEGORIES
    df_aug = df_robust.copy()
    df_aug["category"] = df_aug["corruption"].map(lambda c: cats.get(c, "Other"))
    clip_aug  = df_aug[df_aug["prompt"] != "linear_probe"]
    probe_aug = df_aug[df_aug["prompt"] == "linear_probe"]

    rows = []
    for cat in _categories_present(df_robust["corruption"].unique()):
        c = clip_aug[clip_aug["category"]==cat]["robustness_drop_top1"].mean()
        p = probe_aug[probe_aug["category"]==cat]["robustness_drop_top1"].mean()
        rows.append({"category": cat,
                     "clip_avg_drop": round(c,6),
                     "probe_drop": round(p,6),
                     "winner": "CLIP" if c < p else "Probe",
                     "delta": round(abs(c-p),6)})

    p3 = os.path.join(results_dir, "clip_vs_probe_category_summary.csv")
    pd.DataFrame(rows).to_csv(p3, index=False)
    print(f"  ✔  Saved: clip_vs_probe_category_summary.csv")

    return clean_baseline


# ═══════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    if not os.path.exists(INPUT_CSV):
        print(f"ERROR: {INPUT_CSV} not found. Run main.py first.")
        exit(1)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"Reading {INPUT_CSV} …")
    df = pd.read_csv(INPUT_CSV)
    print(f"  {len(df)} rows  |  "
          f"{df['corruption'].nunique()} corruptions  |  "
          f"{df['prompt'].nunique()} prompts (incl. probe)  |  "
          f"severities {sorted(df['severity'].unique())}")

    print("\n── Saving missing baseline CSVs ──")
    save_baselines(df, RESULTS_DIR)

    print("\n── Generating Panel figure (4 panels) ──")
    plot_clip_vs_probe_comparison(df, OUTPUT_FILE)

    print("\n── Generating Slope charts (per corruption) ──")
    plot_clip_probe_slope_chart(df, OUTPUT_FILE)

    print(f"\n✅  Done.  Output in '{RESULTS_DIR}/'")