# Zero-Shot Image Classification Robustness Research

A research-oriented project for evaluating CLIP zero-shot performance on CIFAR-100, measuring prompt sensitivity, corruption robustness, and linear probe comparison.

---

## 🚀 Project Overview

This repository implements a complete zero-shot robustness pipeline for vision-language models using CLIP-style prompt templates and CIFAR-100 image data.

Key features:
- Zero-shot classification across 13 hand-crafted prompt templates
- Clean performance evaluation with Top-1 and Top-5 metrics
- Robustness testing on common corruptions such as blur, noise, occlusion, lighting, and compression
- Adaptive evaluation strategies and progressive corruption testing
- Linear probe baseline comparison on CLIP image embeddings
- Visualization dashboard generation via Streamlit

---

## 📁 Repository Structure

- `main.py` — Primary evaluation pipeline for dataset setup, CLIP inference, robustness testing, and report generation
- `run_visualize.py` — Standalone script to regenerate plots from saved CSV results
- `UI.py` — Streamlit dashboard for viewing saved visualizations and results
- `config.py` — Dataset and experiment configuration, prompt templates, corruption definitions
- `data_loader.py` — Efficient dataset loading, corruption application, and data batching
- `clip_wrapper.py` — CLIP model wrapper with image/text embedding caching and optimization
- `zeroshot_eval.py` — Zero-shot evaluation and corruption robustness evaluation utilities
- `analysis.py` — Prompt resilience analysis, adaptive testing logic, and report generation helpers
- `visualization/` — Plot generation modules and visualization helpers
- `results_zero_shot_research/` — Default output folder for CSV results and saved PNG visualizations

---

## 🧠 What This Project Evaluates

1. **Zero-Shot Prompt Performance**
   - Evaluates how different prompt templates affect CLIP accuracy on CIFAR-100.
   - Computes clean Top-1 and Top-5 accuracy for every prompt.

2. **Robustness to Corruptions**
   - Applies image corruptions at multiple severity levels.
   - Measures accuracy drop from clean baseline for each prompt.
   - Includes blur, noise, occlusion, lighting shifts, and JPEG compression.

3. **Linear Probe Baseline**
   - Trains a logistic regression probe on CLIP image features.
   - Compares the probe to zero-shot CLIP performance under clean and corrupted conditions.

4. **Visual Analysis**
   - Generates high-quality plots for prompt ranking, resilience heatmaps, severity curves, and probe comparisons.
   - Visualizations are produced from saved CSV outputs so GPU-intensive inference does not need to be rerun.

---

## 🔧 Installation

Recommended Python environment: `3.11+` with GPU support for best performance.

Install dependencies:

```bash
pip install -r requirements.txt
```

If you do not have a GPU, the project will run on CPU, but inference and robustness testing may be slower.

---

## 📦 Dataset Setup

The repository expects CIFAR-100 image data organized in a directory structure like:

```text
cifar-100-python_processed/
  train/<class_name>/*.png
  val/<class_name>/*.png
  test/<class_name>/*.png
```

By default, `config.py` uses:

- `TRAIN_DIR = cifar-100-python_processed/train`
- `VAL_DIR = cifar-100-python_processed/val`
- `TEST_DIR = cifar-100-python_processed/test`

The output directory for results is:

- `results_zero_shot_research/`

---

## ▶️ Running the Full Evaluation Pipeline

From the repository root:

```bash
python main.py
```

This will:
- initialize CLIP
- load CIFAR-100 validation and test images
- compute zero-shot performance for prompt templates
- run robustness tests on selected corruptions
- save results as CSV files
- generate visualization PNG files

---

## 📊 Generate Visualizations Only

If you already have `clean_performance.csv` and `robustness_results.csv`, run:

```bash
python run_visualize.py
```

Optional arguments:

```bash
python run_visualize.py --results_dir my_results --out_dir my_plots
python run_visualize.py --clean path/to/clean_performance.csv --robust path/to/robustness_results.csv
python run_visualize.py --no_robust
```

---

## 🌐 Launch the Dashboard

Open the Streamlit dashboard with:

```bash
streamlit run UI.py
```

The dashboard displays saved plots and summary metrics from `results_zero_shot_research/`.

---

## 🧪 Expected Outputs

The pipeline produces these key result files:

- `results_zero_shot_research/clean_performance.csv`
- `results_zero_shot_research/robustness_results.csv`
- `results_zero_shot_research/clean_baseline_cache.csv`
- `results_zero_shot_research/linear_probe_clean_performance.csv`
- `results_zero_shot_research/*.png`
- `results_zero_shot_research/standard_summary.json`
- `results_zero_shot_research/standard_comprehensive_resilience_analysis.json`

---

## 📝 Notes

- `main.py` includes adaptive evaluation logic to reduce GPU cost when needed.
- Prompt templates are defined in `config.py` and include descriptive and dataset-specific variations.
- Corruptions are implemented using `albumentations` and support severity scaling.

---

## 📚 Dependencies

Key Python packages:

- `torch`
- `transformers`
- `open_clip_torch`
- `albumentations`
- `pandas`
- `numpy`
- `scikit-learn`
- `matplotlib`
- `seaborn`
- `streamlit`
- `torchvision`
- `tqdm`

See `requirements.txt` for the full dependency list.

---

## 💡 Suggested Improvements

- add a dataset download / preprocessing script for CIFAR-100
- support configurable prompt selection through CLI args
- export additional robustness metrics such as AUC of severity curves
- include a model comparison mode with alternative CLIP backbones

---

## 📞 Contact

This README was generated for the Zero-Shot Image Classification research project in the repository.
