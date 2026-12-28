"""
Tests for the evaluation metric definitions, including the alias identities
the report relies on.
"""
import numpy as np
import pytest
from sklearn.metrics import average_precision_score, f1_score, recall_score

from backend.evaluation.metrics import (
    METRIC_ALIASES,
    classification_metrics,
    expected_calibration_error,
    latency_percentiles,
    relative_lift,
    threshold_free_metrics,
)


@pytest.fixture
def sample():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=400)
    y_prob = np.clip(y_true * 0.6 + rng.normal(0.2, 0.25, size=400), 0.001, 0.999)
    return y_true, (y_prob >= 0.5).astype(int), y_prob


# ── Alias identities ──────────────────────────────────────────────────────────
def test_accuracy_equals_micro_f1(sample):
    """Accuracy and micro-F1 collapse onto the same number here."""
    y_true, y_pred, _ = sample
    metrics = classification_metrics(y_true, y_pred)
    assert metrics["accuracy"] == pytest.approx(
        f1_score(y_true, y_pred, average="micro")
    )


def test_accuracy_equals_micro_f1_on_degenerate_predictions():
    """The identity must hold even when one class is never predicted."""
    y_true = np.array([0, 0, 0, 1, 1])
    y_pred = np.zeros(5, dtype=int)
    metrics = classification_metrics(y_true, y_pred)
    assert metrics["accuracy"] == pytest.approx(
        f1_score(y_true, y_pred, average="micro", zero_division=0)
    )


def test_recall_equals_tpr_from_confusion_matrix(sample):
    y_true, y_pred, _ = sample
    metrics = classification_metrics(y_true, y_pred)
    cm = metrics["confusion_matrix"]
    assert metrics["recall"] == pytest.approx(cm["tp"] / (cm["tp"] + cm["fn"]))
    assert metrics["recall"] == pytest.approx(recall_score(y_true, y_pred))


def test_pr_auc_equals_average_precision(sample):
    y_true, y_pred, y_prob = sample
    metrics = classification_metrics(y_true, y_pred, y_prob)
    assert metrics["pr_auc"] == pytest.approx(average_precision_score(y_true, y_prob))


def test_alias_table_matches_reported_keys(sample):
    """Every aliased name must be a key the metric block actually reports."""
    y_true, y_pred, y_prob = sample
    metrics = classification_metrics(y_true, y_pred, y_prob)
    for reported in METRIC_ALIASES:
        assert reported in metrics


# ── Calibration ───────────────────────────────────────────────────────────────
def test_ece_is_zero_for_perfectly_calibrated_probabilities():
    """Half the rows at p=0.5 positive, half negative: perfectly calibrated."""
    y_prob = np.full(1000, 0.5)
    y_true = np.array([0, 1] * 500)
    assert expected_calibration_error(y_true, y_prob) == pytest.approx(0.0, abs=1e-9)


def test_ece_is_one_for_maximally_wrong_confidence():
    y_prob = np.ones(100)
    y_true = np.zeros(100, dtype=int)
    assert expected_calibration_error(y_true, y_prob) == pytest.approx(1.0)


def test_ece_handles_probability_zero_without_a_phantom_bucket():
    y_prob = np.zeros(10)
    y_true = np.zeros(10, dtype=int)
    assert expected_calibration_error(y_true, y_prob) == pytest.approx(0.0)


def test_ece_of_empty_input_is_nan():
    assert np.isnan(expected_calibration_error([], []))


def test_ece_is_between_zero_and_one(sample):
    y_true, _, y_prob = sample
    assert 0.0 <= expected_calibration_error(y_true, y_prob) <= 1.0


# ── Threshold-free metrics ────────────────────────────────────────────────────
def test_threshold_free_metrics_are_none_without_scores():
    assert threshold_free_metrics([0, 1], None) == {
        "roc_auc": None, "pr_auc": None, "brier": None, "ece": None,
    }


def test_threshold_free_metrics_are_none_for_a_single_class_fold():
    """A fold with one label has no ROC curve to measure."""
    result = threshold_free_metrics(np.zeros(10, dtype=int), np.full(10, 0.3))
    assert result["roc_auc"] is None


def test_classification_metrics_without_scores_omits_auc(sample):
    """A hard-voting model reports labels only; AUC columns stay empty."""
    y_true, y_pred, _ = sample
    metrics = classification_metrics(y_true, y_pred)
    assert metrics["roc_auc"] is None
    assert metrics["pr_auc"] is None
    assert metrics["f1"] > 0


# ── Metric block shape ────────────────────────────────────────────────────────
def test_confusion_matrix_entries_sum_to_support(sample):
    y_true, y_pred, _ = sample
    metrics = classification_metrics(y_true, y_pred)
    cm = metrics["confusion_matrix"]
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == metrics["support"]["n"]


def test_per_class_f1_averages_to_macro_f1(sample):
    y_true, y_pred, _ = sample
    m = classification_metrics(y_true, y_pred)
    assert m["macro_f1"] == pytest.approx(
        (m["f1_negative_class"] + m["f1_positive_class"]) / 2
    )


def test_perfect_predictions_score_one(sample):
    y_true, _, _ = sample
    m = classification_metrics(y_true, y_true, y_true.astype(float))
    assert m["accuracy"] == 1.0
    assert m["f1"] == 1.0
    assert m["mcc"] == pytest.approx(1.0)
    assert m["roc_auc"] == 1.0


# ── Latency ───────────────────────────────────────────────────────────────────
def test_latency_percentiles_are_ordered():
    stats = latency_percentiles(list(range(1, 101)))
    assert stats["p50_ms"] <= stats["p95_ms"] <= stats["p99_ms"]
    assert stats["n"] == 100


def test_latency_throughput_is_inverse_of_mean():
    stats = latency_percentiles([10.0] * 50)
    assert stats["mean_ms"] == pytest.approx(10.0)
    assert stats["throughput_rps"] == pytest.approx(100.0)


def test_latency_of_empty_sample_is_empty():
    assert latency_percentiles([])["p50_ms"] is None


# ── Lift ──────────────────────────────────────────────────────────────────────
def test_relative_lift_is_a_percentage():
    assert relative_lift(0.6, 0.5) == pytest.approx(20.0)
    assert relative_lift(0.4, 0.5) == pytest.approx(-20.0)


def test_relative_lift_guards_against_a_zero_baseline():
    """A baseline that scores zero would otherwise divide by zero."""
    assert relative_lift(0.6, 0.0) is None
    assert relative_lift(None, 0.5) is None
    assert relative_lift(0.6, None) is None


def test_relative_lift_suppresses_a_negative_baseline():
    """A random guesser's MCC can be negative.

    Dividing by its absolute value would report a worse-than-chance baseline
    as a spectacular improvement.
    """
    assert relative_lift(0.47, -0.02) is None


def test_relative_lift_suppresses_a_near_zero_baseline():
    """Four-digit percentages against a ~0 denominator are noise, not signal."""
    assert relative_lift(0.6, 0.005) is None
    assert relative_lift(0.6, 0.5) is not None
