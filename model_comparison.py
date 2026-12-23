"""
model_comparison.py
===================
Cross-model summary built from the per-model results written by main.py.
No GPU required; main.py runs it automatically at the end.

    python model_comparison.py

Reads   <RESULTS_DIR>/<model>/prompt_summary.csv             (custom suite)
        <RESULTS_DIR>/<model>/cifar100c/prompt_summary.csv   (CIFAR-100-C)

Writes  <RESULTS_DIR>/model_comparison.csv
            one row per model x suite x classifier of interest: the default
            prompt, the best and worst single template, each prompt ensemble
            and the linear probe, with clean accuracy, mean corrupted accuracy,
            mean and relative drop, and 95% confidence intervals
        <RESULTS_DIR>/model_comparison_overview.csv
            one row per model x suite: how much prompt wording matters
            (spread across single templates) next to how much the corruption
            type matters (spread across corruptions)
        <RESULTS_DIR>/model_comparison.png
"""

import os
import json

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import RESULTS_DIR

DEFAULT_PROMPT = "a photo of a {}"
PROBE = "linear_probe"
SUITES = {"custom": "", "cifar100c": "cifar100c"}
SUITE_TITLES = {"custom": "Custom corruption suite", "cifar100c": "CIFAR-100-C"}

ROLE_COLORS = {
    "default prompt":  "#7A9BE0",
    "best template":   "#3A6FD8",
    "ensemble":        "#2D9B5A",
    "linear probe":    "#E05A3A",
}


def _model_name(model_dir):
    """Model id recorded by main.py, falling back to the folder name."""
    for sub in SUITES.values():
        path = os.path.join(model_dir, sub, "standard_summary.json")
        if os.path.exists(path):
            try:
                with open(path) as f:
                    return json.load(f)["execution_info"]["model"]
            except Exception:
                pass
    return os.path.basename(model_dir)


def _load(results_dir):
    """Yield (model, suite, prompt_summary df, robustness df or None)."""
    if not os.path.isdir(results_dir):
        return
    for entry in sorted(os.listdir(results_dir)):
        model_dir = os.path.join(results_dir, entry)
        if not os.path.isdir(model_dir):
            continue
        for suite, sub in SUITES.items():
            folder = os.path.join(model_dir, sub)
            summary_path = os.path.join(folder, "prompt_summary.csv")
            if not os.path.exists(summary_path):
                continue
            robust_path = os.path.join(folder, "robustness_results.csv")
            robust = pd.read_csv(robust_path) if os.path.exists(robust_path) else None
            yield _model_name(model_dir), suite, pd.read_csv(summary_path), robust


def build(results_dir=RESULTS_DIR):
    """Write the comparison CSVs and figure. Returns the long-format DataFrame."""
    rows, overview = [], []

    for model, suite, summary, robust in _load(results_dir):
        templates = summary[summary["kind"] == "template"]
        ensembles = summary[summary["kind"] == "ensemble"]
        probe = summary[summary["kind"] == PROBE]

        picks = []
        if (templates["prompt"] == DEFAULT_PROMPT).any():
            picks.append(("default prompt",
                          templates[templates["prompt"] == DEFAULT_PROMPT].iloc[0]))
        if len(templates):
            picks.append(("best template",
                          templates.loc[templates["mean_corrupted_top1"].idxmax()]))
            picks.append(("worst template",
                          templates.loc[templates["mean_corrupted_top1"].idxmin()]))
        for _, row in ensembles.iterrows():
            picks.append(("ensemble", row))
        for _, row in probe.iterrows():
            picks.append(("linear probe", row))

        for role, row in picks:
            record = {"model": model, "suite": suite, "role": role}
            record.update(row.to_dict())
            rows.append(record)

        if len(templates):
            item = {
                "model": model, "suite": suite,
                "n_templates": len(templates),
                "template_clean_top1_min": templates["clean_top1"].min(),
                "template_clean_top1_max": templates["clean_top1"].max(),
                "template_corrupted_top1_min": templates["mean_corrupted_top1"].min(),
                "template_corrupted_top1_max": templates["mean_corrupted_top1"].max(),
                "prompt_spread_corrupted_top1":
                    templates["mean_corrupted_top1"].max() - templates["mean_corrupted_top1"].min(),
                "prompt_spread_drop":
                    templates["mean_drop_top1"].max() - templates["mean_drop_top1"].min(),
            }
            if robust is not None:
                names = set(templates["prompt"])
                per_corr = (robust[robust["prompt"].isin(names)]
                            .groupby("corruption")["robustness_drop_top1"].mean())
                item.update({
                    "n_corruptions": int(per_corr.size),
                    "easiest_corruption": per_corr.idxmin(),
                    "hardest_corruption": per_corr.idxmax(),
                    "corruption_spread_drop": float(per_corr.max() - per_corr.min()),
                })
            overview.append(item)

    if not rows:
        print(f"No prompt_summary.csv found under {results_dir}; nothing to compare.")
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(results_dir, "model_comparison.csv"), index=False)
    pd.DataFrame(overview).to_csv(
        os.path.join(results_dir, "model_comparison_overview.csv"), index=False)
    print(f"  Saved: model_comparison.csv ({df['model'].nunique()} models), "
          f"model_comparison_overview.csv")

    try:
        _plot(df, os.path.join(results_dir, "model_comparison.png"))
    except Exception as e:
        print(f"  [WARN] model_comparison.png not written: {e}")
    return df


def _short_model(name):
    return name.split("/")[-1].replace("clip-vit-", "ViT-").replace("CLIP-ViT-", "ViT-")


def _plot(df, path):
    """Mean corrupted Top-1 per model for the key classifiers, with 95% CIs;
    the tick above each bar is the clean accuracy of the same classifier."""
    suites = [s for s in SUITES if s in set(df["suite"])]
    models = list(dict.fromkeys(df["model"]))
    has_ci = "mean_corrupted_top1_ci_low" in df.columns

    fig, axes = plt.subplots(len(suites), 1, figsize=(max(10, 2.6 * len(models) + 3), 5.0 * len(suites)),
                             squeeze=False)
    fig.patch.set_facecolor("#FAFBFD")

    for ax, suite in zip(axes[:, 0], suites):
        sub = df[(df["suite"] == suite) & (df["role"] != "worst template")]
        # one bar per (role, prompt): ensembles keep separate bars
        series = list(dict.fromkeys(
            (r, p if r == "ensemble" else "") for r, p in zip(sub["role"], sub["prompt"])))
        width = 0.8 / max(1, len(series))
        for j, (role, prompt) in enumerate(series):
            xs, ys, lo, hi, clean = [], [], [], [], []
            for i, model in enumerate(models):
                m = sub[(sub["model"] == model) & (sub["role"] == role)]
                if role == "ensemble":
                    m = m[m["prompt"] == prompt]
                if m.empty:
                    continue
                r = m.iloc[0]
                xs.append(i + (j - (len(series) - 1) / 2) * width)
                ys.append(100 * r["mean_corrupted_top1"])
                clean.append(100 * r["clean_top1"])
                if has_ci:
                    lo.append(100 * (r["mean_corrupted_top1"] - r["mean_corrupted_top1_ci_low"]))
                    hi.append(100 * (r["mean_corrupted_top1_ci_high"] - r["mean_corrupted_top1"]))
            label = prompt.replace("ensemble: ", "ensemble, ") if role == "ensemble" else role
            base = ROLE_COLORS.get(role, "#5A6880")
            alpha = 0.65 if (role == "ensemble" and "13" in prompt) else 1.0
            ax.bar(xs, ys, width * 0.92, color=base, alpha=alpha, label=label, zorder=3,
                   yerr=[lo, hi] if has_ci and lo else None,
                   error_kw=dict(ecolor="#1A1A2E", lw=1, capsize=2))
            ax.scatter(xs, clean, marker="_", s=260, color="#1A1A2E", lw=1.6, zorder=4,
                       label="clean accuracy" if j == 0 else None)

        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([_short_model(m) for m in models], fontsize=10)
        ax.set_ylabel("Top-1 accuracy (%)", fontsize=10.5)
        ax.set_title(f"{SUITE_TITLES.get(suite, suite)}: mean accuracy under corruption "
                     f"(bars) vs clean (ticks)", fontsize=12, fontweight="bold", loc="left")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", color="#E4E8F0", lw=0.6, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(fontsize=8.5, ncol=6, frameon=False, loc="upper center",
                  bbox_to_anchor=(0.5, -0.09))

    plt.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print("  Saved: model_comparison.png")


if __name__ == "__main__":
    build()
