"""
Metric definitions for the offline evaluation harness.

Two identities hold inside this protocol — single-label binary classification
scored at one fixed threshold — and are reported as aliases rather than as
separate columns, with ``backend/tests/test_evaluation_metrics.py`` pinning
each one:

* **Accuracy = micro-averaged F1.** With one label per row, every error is
  simultaneously one false positive and one false negative, so the micro-
  averaged precision, recall and F1 all collapse onto the fraction of correct
  rows. Reporting both would be reporting the same number twice.
* **PR-AUC = Average Precision.** Average precision is the step-wise
  summation used to compute the area under the precision-recall curve.
* **Recall = TPR = Sensitivity**, all three being ``tp / (tp + fn)``.
"""
import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)

#: Metric aliases surfaced in the report, as {reported name: equivalent names}.
METRIC_ALIASES = {
    "accuracy": ["micro_f1"],
    "recall": ["tpr", "sensitivity"],
    "pr_auc": ["average_precision"],
}


def expected_calibration_error(y_true, y_prob, n_bins=10):
    """Equal-width expected calibration error.

    Probabilities are grouped into ``n_bins`` buckets over [0, 1]; each
    bucket contributes the gap between its mean predicted probability and its
    observed positive rate, weighted by how many rows it holds. Zero means the
    stated confidence matches reality; the metric is undefined on an empty
    input and returns ``nan`` there.
    """
    y_true = np.asarray(y_true, dtype="float64")
    y_prob = np.asarray(y_prob, dtype="float64")
    if y_true.size == 0:
        return float("nan")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # ``right=True`` with a clip keeps probability 0.0 inside the first bucket
    # instead of in a phantom bucket of its own.
    bucket = np.clip(np.digitize(y_prob, edges[1:-1], right=True), 0, n_bins - 1)

    error = 0.0
    for b in range(n_bins):
        mask = bucket == b
        weight = mask.sum()
        if weight == 0:
            continue
        error += (weight / y_true.size) * abs(y_prob[mask].mean() - y_true[mask].mean())
    return float(error)


def threshold_free_metrics(y_true, y_prob):
    """Metrics computed from scores rather than from hard labels.

    Returns ``None`` for every entry when the model cannot produce scores (a
    hard-voting ensemble, for instance) or when the fold holds a single class.
    """
    if y_prob is None:
        return {"roc_auc": None, "pr_auc": None, "brier": None, "ece": None}

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype="float64")
    if len(np.unique(y_true)) < 2:
        return {"roc_auc": None, "pr_auc": None, "brier": None, "ece": None}

    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        # Average precision is the area under the precision-recall curve.
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": expected_calibration_error(y_true, y_prob),
    }


def classification_metrics(y_true, y_pred, y_prob=None):
    """Full metric block for one model on one fold.

    ``accuracy`` is also the micro-averaged F1 and ``recall`` is also the true
    positive rate; see the module docstring. Threshold-free entries are
    ``None`` when ``y_prob`` is not available.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    correct = int((y_true == y_pred).sum())

    per_class = f1_score(y_true, y_pred, labels=[0, 1], average=None, zero_division=0)

    metrics = {
        # Identical to micro-F1 under single-label classification.
        "accuracy": correct / len(y_true) if len(y_true) else float("nan"),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        # Identical to TPR and sensitivity.
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_negative_class": float(per_class[0]),
        "f1_positive_class": float(per_class[1]),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "support": {
            "n": int(len(y_true)),
            "positives": int((y_true == 1).sum()),
            "negatives": int((y_true == 0).sum()),
        },
    }
    metrics.update(threshold_free_metrics(y_true, y_prob))
    return metrics


def latency_percentiles(samples_ms):
    """p50/p95/p99 plus mean and throughput for a list of per-call latencies."""
    values = np.asarray(samples_ms, dtype="float64")
    if values.size == 0:
        return {"n": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None,
                "mean_ms": None, "throughput_rps": None}

    mean_ms = float(values.mean())
    return {
        "n": int(values.size),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "mean_ms": mean_ms,
        "throughput_rps": float(1000.0 / mean_ms) if mean_ms > 0 else None,
    }


#: Baselines at or below this score make a ratio meaningless rather than
#: impressive: dividing by a near-zero denominator manufactures four-digit
#: percentages that say nothing about the model.
MIN_LIFT_BASELINE = 0.01


def relative_lift(model_value, baseline_value):
    """Percentage improvement of a model metric over a baseline metric.

    Returns ``None`` when either side is missing, or when the baseline is at
    or below :data:`MIN_LIFT_BASELINE` — including the negative correlation a
    random guesser can score on MCC, where ``abs()`` would otherwise turn a
    worse-than-chance baseline into a flattering ratio.
    """
    if model_value is None or baseline_value is None:
        return None
    if baseline_value <= MIN_LIFT_BASELINE:
        return None
    return float((model_value - baseline_value) / baseline_value * 100.0)
