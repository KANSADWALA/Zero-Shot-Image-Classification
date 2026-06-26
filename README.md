# CLIP Zero-Shot Robustness Analysis

> **Prompt Engineering & Robustness Evaluation of Vision–Language Models on CIFAR-100**

A research framework evaluating how natural language prompt templates and real-world image corruptions affect zero-shot classification performance of CLIP (ViT-B/32). The study benchmarks 13 prompt templates across 9 corruption types at 3 severity levels, and compares zero-shot CLIP against a supervised linear probe baseline.

---

## Table of Contents

- [Overview](#overview)
- [Research Objectives](#research-objectives)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Dataset](#dataset)
- [Configuration](#configuration)
- [Usage](#usage)
- [Methodology](#methodology)
- [Results & Outputs](#results--outputs)
- [Visualizations](#visualizations)
- [Key Findings](#key-findings)
- [Design Decisions & Known Pitfalls](#design-decisions--known-pitfalls)
- [Citation](#citation)

---

## Overview

This project investigates zero-shot image classification using OpenAI's CLIP model (ViT-B/32) on CIFAR-100, with three core research dimensions:

1. **Prompt Engineering** — 13 natural language prompt templates are evaluated, ranging from generic (`"a photo of a {}"`) to domain-specific (`"a wild {} in its natural habitat"`).
2. **Robustness Analysis** — Classification accuracy is measured under 9 types of image corruption (blur, noise, occlusion, lighting, compression) at severity levels 1, 3, and 5.
3. **Combined Insight** — The interaction between prompt choice and corruption type is analyzed to identify prompts that are most resilient under degraded conditions.

A logistic regression **linear probe** trained on CLIP features provides a supervised upper-bound baseline for all comparisons.

---

## Research Objectives

### 1. Prompt Engineering
- Develop and evaluate multiple prompt templates for zero-shot classification.
- Identify prompt structures that maximize Top-1 and Top-5 accuracy on CIFAR-100.
- Quantify the performance gap between the best and worst prompt.

### 2. Robustness Analysis
- Simulate real-world image corruptions: Gaussian noise, motion blur, JPEG compression, random occlusion, and lighting shifts.
- Measure accuracy degradation at three severity levels (mild → severe).
- Compare zero-shot CLIP robustness against a supervised linear probe baseline.

### 3. Combined Insight
- Investigate whether certain prompt templates are inherently more resilient to image corruptions.
- Rank prompts by a **resilience score** (1 − average robustness drop).
- Identify corruption-specific prompt recommendations.

---

## Project Structure

```
.
├── main.py                          # Main pipeline entry point
├── config.py                        # All hyperparameters, templates, corruptions
├── clip_wrapper.py                  # CLIP model wrapper with embedding caching
├── zeroshot_eval.py                 # Zero-shot eval, robustness test, linear probe
├── data_setup.py                    # CIFAR-100 download & directory setup
├── data_loader.py                   # PyTorch Dataset & parallel image loading
├── analysis.py                      # Robustness analysis utilities
├── run_visualize.py                 # Standalone visualization runner (no GPU needed)
│
├── visualization/
│   ├── __init__.py
│   ├── visualization.py             # Full publication-quality visualization suite
│   └── clip_probe_visualization.py  # CLIP vs linear probe comparison figures
│
└── results_zero_shot_research/      # Auto-generated output directory
    ├── clean_performance.csv
    ├── robustness_results.csv
    ├── clean_baseline_cache.csv
    ├── linear_probe_clean_performance.csv
    ├── standard_summary.json
    ├── standard_comprehensive_resilience_analysis.json
    └── *.png                        # All visualization outputs
```

---

## Setup & Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU strongly recommended (CPU inference is supported but slow)

### Install Dependencies

```bash
pip install torch torchvision
pip install transformers
pip install albumentations
pip install scikit-learn
pip install pandas numpy matplotlib seaborn
pip install tqdm
pip install adjustText          # optional: improves label layout in scatter plots
pip install scipy               # optional: enables KDE in distribution plots
```

### Clone & Run

```bash
git clone <your-repo-url>
cd <repo-name>
python main.py
```

On first run, CIFAR-100 is automatically downloaded via `torchvision` and extracted into a class-organized directory structure under `cifar-100-python_processed/`.

---

## Dataset

**CIFAR-100** — 100-class image classification benchmark.

| Split      | Images   | Source                          |
|------------|----------|---------------------------------|
| Train      | ~40,000  | torchvision (after val split)   |
| Validation | ~10,000  | 20% sampled from training set   |
| Test       | 10,000   | torchvision official test set   |

Images are 32×32 pixels, upsampled to 224×224 by the CLIP preprocessor. The validation set is used for all zero-shot and robustness evaluations.

---

## Configuration

All key settings are centralized in `config.py`.

### Prompt Templates (13 total)

| Category              | Template                                      |
|-----------------------|-----------------------------------------------|
| Default               | `a photo of a {}`                             |
| Visual Context        | `a blurry image of a {}`                      |
| Visual Context        | `a microscopic image of a {}`                 |
| Descriptive Adjective | `a high resolution image of a {}`             |
| Descriptive Adjective | `a low-light photo of a {}`                   |
| Descriptive Adjective | `a close-up photo of a {}`                    |
| Descriptive Adjective | `a cropped image of a {}`                     |
| Descriptive Adjective | `a bright photo of a {}`                      |
| Descriptive Adjective | `a black and white photo of a {}`             |
| Dataset-Appropriate   | `a realistic photo of a {}`                   |
| Dataset-Appropriate   | `a wild {} in its natural habitat`            |
| Dataset-Appropriate   | `a {} photographed outdoors`                  |
| Additional            | `a painting of a {}`                          |

### Corruption Types (9 total)

| Category    | Corruption            | Implementation              |
|-------------|-----------------------|-----------------------------|
| Blur        | `gaussian_blur`       | Albumentations GaussianBlur |
| Blur        | `motion_blur`         | Albumentations MotionBlur   |
| Noise       | `gaussian_noise`      | Albumentations GaussNoise   |
| Noise       | `salt_pepper_noise`   | Albumentations CoarseDropout|
| Occlusion   | `random_occlusion`    | Albumentations CoarseDropout|
| Occlusion   | `cutout`              | Albumentations CoarseDropout|
| Lighting    | `brightness`          | RandomBrightnessContrast    |
| Lighting    | `contrast`            | RandomBrightnessContrast    |
| Compression | `jpeg`                | Albumentations ImageCompression |

**Severity Levels:** `[1, 3, 5]` — following the ImageNet-C convention.

### Key Hyperparameters

```python
MODEL_NAME   = "openai/clip-vit-base-patch32"
BATCH_SIZE   = 64
MAX_WORKERS  = 4
DEVICE       = "cuda"  # auto-detected
```

---

## Usage

### Full Evaluation (Recommended)

```bash
python main.py
```

Runs all 13 templates × 9 corruptions × 3 severity levels on 3,000 validation images. Results are saved to `results_zero_shot_research/`.

### Regenerate Visualizations Only (No GPU Required)

After a full run, plots can be regenerated from saved CSVs without re-running inference:

```bash
python run_visualize.py
```

Optional overrides:

```bash
python run_visualize.py --results_dir my_results --out_dir my_plots
python run_visualize.py --clean path/to/clean.csv --robust path/to/robust.csv
python run_visualize.py --no_robust   # clean-data plots only
```

### Programmatic Usage

```python
from main import main

# Full evaluation
summary, df_clean, df_robust = main(adaptive_mode=False, force_full_evaluation=True)

# Adaptive mode (scales test scope to system speed)
summary, df_clean, df_robust = main(adaptive_mode=True, force_full_evaluation=False)
```

---

## Methodology

### Zero-Shot Classification

For each prompt template and each CIFAR-100 class, a text embedding is computed via CLIP's text encoder. Image embeddings are compared to all 100 class text embeddings using cosine similarity; the class with the highest similarity is the predicted label.

```
similarity(image, class_k) = image_emb · text_emb(template.format(class_k))
predicted_class = argmax_k similarity(image, class_k)
```

Top-1 and Top-5 accuracies are reported for each template.

### Robustness Testing

For each corruption type and severity level, images are transformed using the Albumentations library before being passed to CLIP. The **robustness drop** is the difference between clean and corrupted Top-1 accuracy:

```
robustness_drop = clean_top1 - corrupted_top1
```

A **clean baseline cache** is computed once per run and shared across all corruptions, avoiding redundant GPU passes.

### Linear Probe Baseline

A logistic regression classifier (scikit-learn, `C=0.1`, `max_iter=1000`) is trained on frozen CLIP image features extracted from the CIFAR-100 training set. It is evaluated on the same validation subset used for zero-shot CLIP, ensuring a fair comparison.

> **Note:** Train-set accuracy is computed separately and is intentionally inflated. Only validation-set accuracy is used for comparison.

### Resilience Ranking

Prompts are ranked by their **average robustness drop** across all corruption types and severity levels. A **resilience score** is derived as `1 − average_drop`. Lower drop = higher resilience.

---

## Results & Outputs

After a full run, the following files are written to `results_zero_shot_research/`:

| File | Description |
|------|-------------|
| `clean_performance.csv` | Top-1 / Top-5 accuracy per prompt on clean images |
| `robustness_results.csv` | Per-corruption, per-severity, per-prompt accuracy results |
| `clean_baseline_cache.csv` | Shared clean baseline used during robustness testing |
| `linear_probe_clean_performance.csv` | Probe validation accuracy |
| `standard_summary.json` | Execution summary and best-prompt statistics |
| `standard_comprehensive_resilience_analysis.json` | Full resilience ranking with per-corruption breakdown |

---

## Visualizations

The following publication-quality figures are generated automatically:

| File | Description |
|------|-------------|
| `prompt_performance.png` | Horizontal bar chart — Top-1/5 per prompt, sorted by accuracy |
| `top1_vs_top5_scatter.png` | Scatter with marginals — Top-1 vs Top-5, bubble = gap |
| `prompt_resilience.png` | Resilience ranking bar chart + per-corruption dot strip |
| `severity_all_corruptions.png` | Accuracy vs severity curves for all corruption types |
| `severity_{corruption}.png` | Individual severity curve per corruption (×9) |
| `prompt_corruption_heatmap.png` | Prompt × corruption heatmap with marginals |
| `scatter_by_corruption.png` | Lollipop chart — accuracy drop per corruption type |
| `scatter_by_severity.png` | Heatmap — corruption × severity accuracy grid |
| `scatter_corruption_summary.png` | Slope chart — clean → corrupted per severity |
| `severity_grouped_bars.png` | Grouped bars by corruption and severity |
| `resilience_score_distribution.png` | Drop distribution: histogram, violin, boxplot |
| `corruption_category_summary.png` | Category-level bar chart with SEM error bars |
| `per_prompt_severity_lines.png` | Small-multiple grid — one panel per prompt |
| `corruption_category_radar.png` | Heatmap + grouped bars — prompt × category |
| `clip_vs_probe_comparison.png` | 4-panel CLIP vs linear probe comparison |
| `clip_vs_probe_comparison_slopes.png` | Per-corruption slope charts, CLIP vs probe |

---

## Key Findings

- **Best clean accuracy** is achieved by `"a black and white photo of a {}"`, demonstrating that photographic style descriptors can outperform generic prompts on CIFAR-100.
- **Most robust prompt** (lowest average robustness drop) is `"a bright photo of a {}"`.
- **Resilience ≠ accuracy** — the prompt with the best clean accuracy is not necessarily the most robust under corruption.
- **Domain-mismatched templates** (e.g., satellite imagery, X-ray, food-specific) consistently score low on both accuracy and resilience due to semantic mismatch with CIFAR-100 content.
- **Noise corruptions** (especially Gaussian noise at severity 5) cause the largest accuracy drops across all prompts.
- **Compression** and **mild blur** (severity 1) have minimal impact on zero-shot accuracy.
- The **linear probe** outperforms zero-shot CLIP on clean images but shows comparable or worse robustness drop on heavily corrupted inputs in several categories, highlighting a trade-off between supervised and zero-shot approaches.

---

## Design Decisions & Known Pitfalls

### Data Leakage in Linear Probe Evaluation
The probe must be evaluated on the **validation set**, not the training set. Training-set accuracy is inflated because the probe was fitted on those exact features. This project explicitly computes and reports `probe_val_acc` on the same held-out images used for CLIP evaluation.

### Baseline Caching
Computing a clean baseline for every corruption independently would mean 9× redundant GPU passes. Instead, `compute_clean_baseline()` is called once before the corruption loop, and the result is passed as `clean_results=shared_clean_baseline` to every `robustness_test()` call.

### Template Scope in Resilience Ranking
A `min(3, ...)` cap that limits robustness testing to only the top 3 prompts makes resilience rankings statistically meaningless (best–worst gap can collapse to near zero). All 13 templates are evaluated in robustness testing.

### Early Stopping Must Be Template-Aware
Checking only one template's baseline accuracy to halt severity testing causes premature termination when domain-mismatched templates score poorly. Early stopping is only triggered when **all** templates in a corruption fall below the threshold.

### CSV Serialization of NumPy Arrays
Columns like `predictions` and `true_labels` containing NumPy arrays must be dropped before saving to CSV. Raw arrays serialize as broken repr strings (`[1 2 3 ...]`) and corrupt reloading.

---

## Citation

If you use this codebase or methodology in your research, please cite:

```bibtex
@misc{clipzeroshot2024,
  title   = {Prompt Engineering and Robustness Analysis of CLIP Zero-Shot Classification},
  author  = {[Author Name]},
  year    = {2024},
  note    = {CIFAR-100 · CLIP ViT-B/32 · 13 Prompt Templates · 9 Corruption Types},
}
```

### References

- Radford, A. et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision*. ICML.
- Hendrycks, D. & Dietterich, T. (2019). *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*. ICLR.
- Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. Technical Report.

---

*CLIP Zero-Shot Robustness Study · CLIP ViT-B/32 · CIFAR-100 · 9 Corruptions · 13 Prompt Templates*