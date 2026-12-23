import numpy as np
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader
from config import MAX_WORKERS, PREFETCH_FACTOR, SEED, ENSEMBLE_PREFIX, PROBE_C_GRID
from data_loader import ImageDataset, custom_collate_fn


# ---------------------------------------------------------------------------
# SHARED BUILDING BLOCKS
# ---------------------------------------------------------------------------

def extract_image_embeddings(clipwrap, image_list=None, corruption_fn=None, desc=None,
                             num_workers=None, dataset=None):
    """
    Encode a list of images once and return their CLIP embeddings and labels.

    Image embeddings do not depend on the prompt, so they are computed a single
    time per (corruption, severity) and then reused for every prompt template
    and for the linear probe. This guarantees that all of them are scored on
    exactly the same (corrupted) images.

    Args:
        clipwrap (CLIPWrapper): initialized CLIP wrapper
        image_list (list): dicts with 'path', 'class', 'class_idx'
        corruption_fn (callable | None): seeded transform from build_corruption()
        desc (str | None): progress-bar label
        num_workers (int | None): DataLoader workers. Defaults to MAX_WORKERS for
            clean images and is forced to 0 for corrupted images, because the
            seeded corruption is only reproducible when applied in order in a
            single process.
        dataset (Dataset | None): ready-made dataset to encode instead of
            ``image_list`` (e.g. ArrayImageDataset for CIFAR-100-C); read in
            the main process.

    Returns:
        tuple: (embeddings [N, D] float32, labels [N] int)
    """
    if corruption_fn is not None or dataset is not None:
        num_workers = 0
    elif num_workers is None:
        num_workers = MAX_WORKERS

    if dataset is None:
        dataset = ImageDataset(image_list, corruption_fn=corruption_fn)
    loader_kwargs = dict(batch_size=clipwrap.batch_size, shuffle=False,
                         num_workers=num_workers, pin_memory=False,
                         collate_fn=custom_collate_fn)
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = PREFETCH_FACTOR
    dataloader = DataLoader(dataset, **loader_kwargs)

    feats, labels = [], []
    for batch in tqdm(dataloader, desc=desc or "Extracting image features", leave=False):
        feats.append(clipwrap.batch_image_embeddings(batch["image"]))
        labels.extend(batch["class_idx"].numpy())

    return np.vstack(feats), np.array(labels)


def rank_classes(scores):
    """Return class indices sorted from highest to lowest score, per row."""
    return np.argsort(-scores, axis=1)


def topk_accuracy(ranked, labels, topk=(1, 5)):
    """
    Top-k accuracies from a ranked prediction matrix.

    Args:
        ranked (np.ndarray): [N, C] class indices, best first
        labels (np.ndarray): [N] true class indices
        topk (tuple): values of k

    Returns:
        dict: {"top1": float, "top5": float, ...}
    """
    labels = np.asarray(labels).reshape(-1, 1)
    return {f"top{k}": float(np.mean(np.any(ranked[:, :k] == labels, axis=1)))
            for k in topk}


def format_prompt(template, class_name):
    """Fill a template with a class name, writing 'pickup_truck' as 'pickup truck'."""
    return template.format(class_name.replace("_", " "))


def _text_embeddings(clipwrap, classes, template):
    return clipwrap.batch_text_embeddings([format_prompt(template, c) for c in classes])


def build_classifiers(clipwrap, classes, templates, ensembles=None):
    """
    Text classifiers for every single template and every prompt ensemble.

    An ensemble's class embedding is the mean of the L2-normalised embeddings
    of all its templates, re-normalised (as in the CLIP paper).

    Args:
        templates (list): single prompt templates
        ensembles (dict | None): {name: [templates]}

    Returns:
        dict: {name: text embedding matrix [n_classes, D]}, templates first
    """
    classifiers = {t: _text_embeddings(clipwrap, classes, t) for t in templates}
    for name, members in (ensembles or {}).items():
        mean = np.mean([_text_embeddings(clipwrap, classes, t) for t in members], axis=0)
        classifiers[name] = (mean / np.linalg.norm(mean, axis=1, keepdims=True)).astype(np.float32)
    return classifiers


# ---------------------------------------------------------------------------
# LINEAR PROBE
# ---------------------------------------------------------------------------

def train_linear_probe(train_feats, train_labels, val_feats, val_labels, c_grid=PROBE_C_GRID):
    """
    Logistic regression on CLIP image features, with C chosen on the validation split.

    Returns:
        tuple: (fitted probe, {C: validation accuracy})
    """
    from sklearn.linear_model import LogisticRegression

    probes = {c: LogisticRegression(max_iter=1000, C=c).fit(train_feats, train_labels)
              for c in tqdm(c_grid, desc="Tuning probe C")}
    val_acc = {c: float(p.score(val_feats, val_labels)) for c, p in probes.items()}
    print("Probe validation accuracy per C:", val_acc)
    return probes[max(val_acc, key=val_acc.get)], val_acc


def probe_accuracy(probe, feats, labels, topk=(1, 5)):
    """
    Top-k accuracies of the linear probe on pre-computed image features.

    Returns:
        dict: {"top1": float, "top5": float}
    """
    scores = probe.decision_function(feats)
    # decision_function columns follow probe.classes_, map back to class indices
    ranked = np.asarray(probe.classes_)[rank_classes(scores)]
    return topk_accuracy(ranked, labels, topk)


# ---------------------------------------------------------------------------
# PER-IMAGE CORRECTNESS, BOOTSTRAP CONFIDENCE INTERVALS, SUITE RUNNER
# ---------------------------------------------------------------------------

PROBE_NAME = "linear_probe"


def classifier_kind(name):
    """'linear_probe', 'ensemble' or 'template' for a row name."""
    if name == PROBE_NAME:
        return "linear_probe"
    return "ensemble" if name.startswith(ENSEMBLE_PREFIX) else "template"


def _top5(scores):
    """Indices of the five highest scores per row, best first."""
    part = np.argpartition(-scores, 4, axis=1)[:, :5]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1)
    return np.take_along_axis(part, order, axis=1)


def evaluate_embeddings(img_emb, labels, classifiers, probe=None):
    """
    Score image embeddings with every text classifier and, optionally, the probe.

    Returns:
        dict: {name: {"top1": bool [N], "top5": bool [N], "pred": int [N, 5]}}
              keyed by template / ensemble name, plus "linear_probe".
    """
    labels = np.asarray(labels)
    out = {}

    def record(name, top5_idx):
        out[name] = {
            "top1": top5_idx[:, 0] == labels,
            "top5": np.any(top5_idx == labels[:, None], axis=1),
            "pred": top5_idx,
        }

    for name, txt_emb in classifiers.items():
        record(name, _top5(np.dot(img_emb, txt_emb.T)))
    if probe is not None:
        idx = _top5(probe.decision_function(img_emb))
        record(PROBE_NAME, np.asarray(probe.classes_)[idx])
    return out


def bootstrap_weights(n_images, n_boot, seed=SEED):
    """
    Resampling weights for a bootstrap over images.

    Row b holds, for each image, how often it was drawn in resample b divided
    by n_images, so ``weights @ x`` is the vector of bootstrap means of x.

    Returns:
        np.ndarray: float64 [n_boot, n_images]
    """
    rng = np.random.default_rng(seed)
    weights = np.empty((n_boot, n_images), dtype=np.float64)
    for b in range(n_boot):
        weights[b] = np.bincount(rng.integers(0, n_images, n_images), minlength=n_images)
    return weights / n_images


def _ci(boot_means):
    """95% percentile interval for each column of [n_boot, K] bootstrap means."""
    lo, hi = np.percentile(boot_means, [2.5, 97.5], axis=0)
    return lo, hi


def clean_performance_table(clean_eval, weights=None):
    """
    Clean accuracy per text classifier (templates and ensembles; probe excluded).

    Returns:
        pd.DataFrame: 'prompt', 'kind', 'top1', 'top5', 'total_samples',
                      'top1_ci_low', 'top1_ci_high', 'predictions', 'true_labels'
                      ('predictions' is the top-5 index matrix)
    """
    rows = []
    for name, res in clean_eval.items():
        if name == PROBE_NAME:
            continue
        row = {"prompt": name, "kind": classifier_kind(name),
               "top1": float(res["top1"].mean()), "top5": float(res["top5"].mean()),
               "total_samples": int(len(res["top1"]))}
        if weights is not None:
            lo, hi = _ci(weights @ res["top1"].astype(np.float64)[:, None])
            row["top1_ci_low"], row["top1_ci_high"] = float(lo[0]), float(hi[0])
        row["predictions"] = res["pred"]
        rows.append(row)
    return pd.DataFrame(rows)


def run_robustness_suite(conditions, classifiers, clean_eval, probe=None, weights=None):
    """
    Evaluate every classifier (and the probe) on a sequence of corrupted
    conditions and summarise the result.

    Every condition must contain the same images, in the same order, as the
    clean evaluation in ``clean_eval``. That pairing is what allows confidence
    intervals for the accuracy *drop*.

    Args:
        conditions (iterable): yields (corruption, severity, img_emb, labels)
        classifiers (dict): from build_classifiers()
        clean_eval (dict): evaluate_embeddings() on the clean images
        probe: fitted linear probe or None
        weights (np.ndarray | None): bootstrap_weights(); None skips the CIs

    Returns:
        tuple:
          df_robust  - one row per (corruption, severity, classifier) with
                       clean/corrupted accuracy, drops and 95% CIs
          df_summary - one row per classifier: clean accuracy, mean corrupted
                       accuracy, mean and relative drop over all conditions,
                       with 95% CIs
    """
    names = list(clean_eval.keys())
    n_images = len(clean_eval[names[0]]["top1"])
    clean1 = np.stack([clean_eval[n]["top1"] for n in names], axis=1).astype(np.float64)
    clean5 = np.stack([clean_eval[n]["top5"] for n in names], axis=1).astype(np.float64)
    clean1_acc, clean5_acc = clean1.mean(axis=0), clean5.mean(axis=0)
    clean_boot = weights @ clean1 if weights is not None else None

    rows = []
    corrupted_sum = np.zeros_like(clean1)      # per image, summed over conditions
    n_conditions = 0

    for corruption, severity, img_emb, labels in conditions:
        if len(labels) != n_images:
            raise ValueError(
                f"{corruption} s{severity}: {len(labels)} images, but the clean "
                f"evaluation has {n_images}. Conditions must match the clean set.")
        res = evaluate_embeddings(img_emb, labels, classifiers, probe)
        corr1 = np.stack([res[n]["top1"] for n in names], axis=1).astype(np.float64)
        corr5 = np.stack([res[n]["top5"] for n in names], axis=1).astype(np.float64)
        corr1_acc, corr5_acc = corr1.mean(axis=0), corr5.mean(axis=0)
        corrupted_sum += corr1
        n_conditions += 1

        if weights is not None:
            corr_boot = weights @ corr1
            acc_lo, acc_hi = _ci(corr_boot)
            drop_lo, drop_hi = _ci(clean_boot - corr_boot)

        for k, name in enumerate(names):
            row = {
                "corruption": corruption,
                "severity": severity,
                "prompt": name,
                "clean_top1": float(clean1_acc[k]),
                "corrupted_top1": float(corr1_acc[k]),
                "robustness_drop_top1": float(clean1_acc[k] - corr1_acc[k]),
                "clean_top5": float(clean5_acc[k]),
                "corrupted_top5": float(corr5_acc[k]),
                "robustness_drop_top5": float(clean5_acc[k] - corr5_acc[k]),
            }
            if weights is not None:
                row.update({
                    "corrupted_top1_ci_low": float(acc_lo[k]),
                    "corrupted_top1_ci_high": float(acc_hi[k]),
                    "robustness_drop_top1_ci_low": float(drop_lo[k]),
                    "robustness_drop_top1_ci_high": float(drop_hi[k]),
                })
            rows.append(row)

    df_robust = pd.DataFrame(rows)
    if n_conditions == 0:
        return df_robust, pd.DataFrame()

    # Summary over all conditions: mean corrupted accuracy per image, then
    # averaged (and bootstrapped) over images.
    mean_corr = corrupted_sum / n_conditions
    summary = pd.DataFrame({
        "prompt": names,
        "kind": [classifier_kind(n) for n in names],
        "n_images": n_images,
        "n_conditions": n_conditions,
        "clean_top1": clean1_acc,
        "mean_corrupted_top1": mean_corr.mean(axis=0),
        "mean_drop_top1": clean1_acc - mean_corr.mean(axis=0),
    })
    summary["relative_drop_top1"] = summary["mean_drop_top1"] / summary["clean_top1"]
    if weights is not None:
        mean_boot = weights @ mean_corr
        for col, boot in (("clean_top1", clean_boot),
                          ("mean_corrupted_top1", mean_boot),
                          ("mean_drop_top1", clean_boot - mean_boot),
                          ("relative_drop_top1", (clean_boot - mean_boot) / clean_boot)):
            lo, hi = _ci(boot)
            summary[f"{col}_ci_low"], summary[f"{col}_ci_high"] = lo, hi
    return df_robust, summary
