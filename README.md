# Zero-Shot Image Classification Robustness Research

A research-oriented project for evaluating CLIP zero-shot performance on CIFAR-100, measuring prompt sensitivity, corruption robustness, and linear probe comparison.

---

## 🚀 Project Overview

This repository benchmarks how prompt wording and image corruption affect zero-shot CLIP classification on CIFAR-100, across several backbones, and compares zero-shot CLIP with a supervised linear probe on the same features.

Key features:
- Several CLIP backbones evaluated in one run (`MODEL_NAMES` in `config.py`)
- 13 hand-crafted prompt templates plus two prompt ensembles (the 13 study templates, and the 80 CLIP ImageNet templates)
- Evaluation on the full 10,000-image CIFAR-100 test split
- Two corruption suites at five severities: **CIFAR-100-C** (downloaded automatically) and a custom albumentations suite
- Linear probe baseline on CLIP image embeddings
- 95% bootstrap confidence intervals and paired significance tests
- Publication-style figures and a Streamlit dashboard

---

## 📁 Repository Structure

- `main.py` — Full pipeline: every model, both corruption suites, reports and figures
- `config.py` — Models, prompts, ensembles, corruptions, evaluation and run settings
- `cifar100c.py` — Automatic download and loading of CIFAR-100-C
- `clip_wrapper.py` — CLIP model wrapper (image/text embeddings, text cache, threaded preprocessing)
- `data_setup.py` / `data_loader.py` — CIFAR-100 preparation, datasets, seeded corruptions
- `zeroshot_eval.py` — Embedding extraction, prompt classifiers and ensembles, linear probe, robustness suite, bootstrap intervals
- `analysis.py` — Resilience report builder
- `stats_tests.py` — Paired significance tests (Wilcoxon, Friedman) with Holm correction
- `model_comparison.py` — Cross-model tables and figure
- `severity_calibration.py` — PSNR/SSIM per custom corruption and severity
- `run_visualize.py` — Regenerate the figures of one results folder from its CSVs
- `UI.py` — Streamlit dashboard
- `visualization/` — Plot generation modules

---

## 🔧 Installation

Recommended Python environment: `3.11+` with a CUDA GPU.

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Study

```bash
python main.py
```

This will, for every model in `MODEL_NAMES`:
1. prepare CIFAR-100 (first run) and download CIFAR-100-C (first run, about 2.9 GB, resumable),
2. fit the linear probe on the train split,
3. evaluate all prompts, ensembles and the probe on the clean test images,
4. run both corruption suites, scoring everything on identical corrupted images,
5. write CSVs, figures, summary JSON and significance tests.

A finished model/suite is skipped on the next run, so an interrupted run can simply be started again. Set `FORCE_RERUN = True` in `config.py` to recompute.

The full study is a multi-hour run. To shorten it, comment out entries in `MODEL_NAMES`, set `RUN_CUSTOM_SUITE = False`, or set `EVAL_SAMPLES_PER_CLASS` to an integer.

Other scripts (no GPU needed):

```bash
python stats_tests.py                 # re-run significance tests for every results folder
python model_comparison.py            # rebuild the cross-model tables and figure
python severity_calibration.py        # PSNR/SSIM of the custom suite
python run_visualize.py --results_dir "results_zero_shot_research/<model>/cifar100c"
streamlit run UI.py                   # set the results directory in the sidebar
```

---

## 🧪 Outputs

```text
results_zero_shot_research/
  model_comparison.csv            key classifiers per model and suite, with 95% CIs
  model_comparison_overview.csv   prompt spread vs corruption spread per model and suite
  model_comparison.png
  <model>/                        custom corruption suite
    clean_performance.csv         clean Top-1/Top-5 per prompt and ensemble (+ CI)
    linear_probe_clean_performance.csv
    robustness_results.csv        per corruption x severity x prompt (+ CIs)
    prompt_summary.csv            clean, mean corrupted, mean and relative drop (+ CIs)
    stats_*.csv, stats_summary.json
    standard_summary.json, standard_comprehensive_resilience_analysis.json
    *.png
    cifar100c/                    the same files for CIFAR-100-C
```

`<model>` is the model id with `/` replaced by `_`.

---

## 🔬 Evaluation Protocol

- **Evaluation set** — the full CIFAR-100 test split (10,000 images) by default. `EVAL_SPLIT` and `EVAL_SAMPLES_PER_CLASS` in `config.py` select a different split or a seeded class-balanced subset for the custom suite. CIFAR-100-C always uses the full test split. The linear probe is trained on the train split, with its regularisation strength `C` chosen on the validation split.
- **Prompts** — class names are inserted with underscores written as spaces (`pickup truck`). Rows named `ensemble: ...` average the text embeddings of all their templates.
- **CIFAR-100-C** — the 15 standard corruptions at severities 1–5 (`CIFAR100C_INCLUDE_EXTRA = True` adds the 4 extra ones). Clean and corrupted images are paired by test index; the labels are checked against the local test split before the run.
- **Custom suite** (albumentations, applied to the 32×32 image before CLIP preprocessing, severities 1–5): `gaussian_blur`, `motion_blur`, `gaussian_noise`, `salt_pepper_noise`, `random_occlusion`, `cutout`, `brightness` (brighter), `contrast` (lower), `jpeg`. Each severity uses one fixed value (`CORRUPTION_LEVELS` in `config.py`).
- **Shared corrupted images** — each corruption and severity is generated once with a fixed seed and encoded once; all prompts, ensembles and the probe are scored on those embeddings.
- **Confidence intervals** — 95% percentile bootstrap over images (`N_BOOTSTRAP` resamples), paired for accuracy drops.
- **Statistics** — prompt- and corruption-level numbers use zero-shot rows only (single templates and ensembles). The linear probe is reported separately and in the CLIP-vs-probe comparisons.
- **Reproducibility** — one `SEED` in `config.py`; two runs produce identical CSVs.

---

## 📝 Notes

- Models are loaded through Hugging Face `transformers` (`CLIPModel`), in half precision on GPU. Any CLIP checkpoint in that format can be added to `MODEL_NAMES`.
- `drop` (clean minus corrupted accuracy) favours prompts that start lower. Read it together with the absolute corrupted accuracy in `prompt_summary.csv`.

---

## 📚 Dependencies

Key Python packages:

- `torch`
- `transformers`
- `albumentations`
- `pandas`
- `numpy`
- `scikit-learn`
- `scikit-image`
- `scipy`
- `matplotlib`
- `seaborn`
- `streamlit`
- `torchvision`
- `tqdm`

See `requirements.txt` for the full dependency list.

---
