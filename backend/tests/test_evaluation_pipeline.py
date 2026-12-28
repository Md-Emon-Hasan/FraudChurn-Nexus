"""
Tests for the leakage controls, the baselines and the report renderer.
"""
import numpy as np
import pandas as pd
import pytest

from backend.evaluation.baselines import (
    RuleBaseline,
    build_baselines,
    predict_with_scores,
)
from backend.evaluation.latency import measure
from backend.evaluation.report import fmt, fmt_pct, render
from backend.features import ECOMMERCE_FEATURE_ORDER, ECOMMERCE_TARGET
from backend.ml.train_ecommerce import (
    apply_aggregates,
    fit_aggregates,
    map_ip_to_country,
    prepare_dataset,
)


@pytest.fixture
def ip_table():
    return pd.DataFrame({
        "lower_bound_ip_address": [500, 1500],
        "upper_bound_ip_address": [1500, 2500],
        "country": ["US", "UK"],
    })


@pytest.fixture
def raw_transactions():
    n = 12
    return pd.DataFrame({
        "user_id": range(n),
        "signup_time": ["2023-01-01 10:00:00"] * n,
        "purchase_time": [f"2023-01-{d + 2:02d} 10:00:00" for d in range(n)],
        "purchase_value": [10 * (i + 1) for i in range(n)],
        "device_id": ["D1", "D2"] * (n // 2),
        "source": ["SEO", "Ads"] * (n // 2),
        "browser": ["Chrome", "Safari"] * (n // 2),
        "sex": ["M", "F"] * (n // 2),
        "age": [30 + i for i in range(n)],
        "ip_address": [1000, 2000] * (n // 2),
        "class": [0, 1] * (n // 2),
    })


# ── Leakage controls ──────────────────────────────────────────────────────────
def test_aggregates_fitted_on_train_do_not_count_test_rows(raw_transactions, ip_table):
    """A device's test-fold occurrences must not inflate its training count.

    This is the leak the original pipeline had: device frequencies were counted
    over the whole table, so a transaction's own later reuse of the device
    raised its feature value before the model ever saw a split.
    """
    prepared = prepare_dataset(raw_transactions, ip_table)
    train = prepared.iloc[:6]
    test = prepared.iloc[6:]

    aggregates = fit_aggregates(train)
    whole_table = fit_aggregates(prepared)

    assert aggregates["device_counts"]["D1"] == 3
    assert whole_table["device_counts"]["D1"] == 6
    # The test fold is projected with the training counts, never its own.
    projected = apply_aggregates(test, aggregates)
    assert set(projected["n_device_occur"]) == {3}


def test_unseen_device_falls_back_to_a_first_sighting(raw_transactions, ip_table):
    prepared = prepare_dataset(raw_transactions, ip_table)
    aggregates = fit_aggregates(prepared.iloc[:2])
    aggregates["device_counts"] = {"OTHER": 9}

    projected = apply_aggregates(prepared, aggregates)
    assert set(projected["n_device_occur"]) == {1}


def test_unseen_ip_falls_back_to_the_rows_own_purchase_value(raw_transactions, ip_table):
    prepared = prepare_dataset(raw_transactions, ip_table)
    aggregates = fit_aggregates(prepared)
    aggregates["ip_amount_totals"] = {}

    projected = apply_aggregates(prepared, aggregates)
    # purchase_over_time = 1000 * amount / (bin + 1); with the fallback the
    # amount is the row's own purchase value, so the feature stays finite.
    assert np.isfinite(projected["purchase_over_time"]).all()


def test_no_row_is_dropped_for_an_infinite_feature(raw_transactions, ip_table):
    """The original recipe divided by a zero-valued latency bin and dropped the
    resulting infinities, silently discarding the fastest ~10% of traffic."""
    prepared = prepare_dataset(raw_transactions, ip_table)
    projected = apply_aggregates(prepared, fit_aggregates(prepared))

    assert len(projected) == len(prepared)
    assert np.isfinite(projected["purchase_over_time"]).all()


def test_apply_aggregates_emits_the_production_contract(raw_transactions, ip_table):
    prepared = prepare_dataset(raw_transactions, ip_table)
    projected = apply_aggregates(prepared, fit_aggregates(prepared))
    assert list(projected.columns) == ECOMMERCE_FEATURE_ORDER + [ECOMMERCE_TARGET]


def test_apply_aggregates_without_a_target_column(raw_transactions, ip_table):
    prepared = prepare_dataset(raw_transactions, ip_table).drop(columns=[ECOMMERCE_TARGET])
    projected = apply_aggregates(prepared, fit_aggregates(prepared))
    assert list(projected.columns) == ECOMMERCE_FEATURE_ORDER


# ── IP mapping ────────────────────────────────────────────────────────────────
def test_vectorised_ip_lookup_matches_the_scalar_one(ip_table):
    from backend.ml.train_ecommerce import transform_ip

    values = [1000, 2000, 4000, 100]
    vectorised = map_ip_to_country(values, ip_table)
    scalar = [transform_ip(v, ip_table) for v in values]
    assert list(vectorised) == scalar


def test_ip_lookup_on_an_empty_range_table():
    empty = pd.DataFrame({
        "lower_bound_ip_address": [], "upper_bound_ip_address": [], "country": [],
    })
    assert list(map_ip_to_country([1, 2], empty)) == ["Unknown Country"] * 2


# ── Baselines ─────────────────────────────────────────────────────────────────
def test_rule_baseline_thresholds_one_column():
    frame = pd.DataFrame({"n_device_occur": [1, 2, 5, 1]})
    rule = RuleBaseline("n_device_occur", 1)
    assert list(rule.fit(frame).predict(frame)) == [0, 1, 1, 0]


def test_rule_baseline_inclusive_threshold():
    frame = pd.DataFrame({"x": [0.0, 0.5, 1.0]})
    assert list(RuleBaseline("x", 0.5, inclusive=True).predict(frame)) == [0, 1, 1]


def test_rule_baseline_probabilities_sum_to_one():
    frame = pd.DataFrame({"x": [0, 3]})
    proba = RuleBaseline("x", 1).predict_proba(frame)
    assert proba.sum(axis=1).tolist() == [1.0, 1.0]
    assert proba[:, 1].tolist() == [0.0, 1.0]


def test_rule_baseline_describes_itself():
    assert RuleBaseline("x", 1).description == "x > 1"
    assert RuleBaseline("x", 1, inclusive=True).description == "x >= 1"


def test_build_baselines_returns_three_floors():
    baselines = build_baselines(0, "x", 1, "My rule")
    assert set(baselines) == {"Majority class", "Stratified random", "My rule"}
    for spec in baselines.values():
        assert spec["description"]


def test_predict_with_scores_handles_an_estimator_without_probabilities():
    class LabelsOnly:
        def predict(self, X):  # noqa: N803
            return np.array([0, 1])

    labels, scores = predict_with_scores(LabelsOnly(), pd.DataFrame({"x": [0, 1]}))
    assert scores is None
    assert list(labels) == [0, 1]


def test_predict_with_scores_handles_a_raising_predict_proba():
    class Broken:
        def predict(self, X):  # noqa: N803
            return np.array([1])

        def predict_proba(self, X):  # noqa: N803
            raise NotImplementedError("hard voting")

    labels, scores = predict_with_scores(Broken(), pd.DataFrame({"x": [0]}))
    assert scores is None
    assert list(labels) == [1]


# ── Latency harness ───────────────────────────────────────────────────────────
def test_measure_discards_warmup_calls():
    calls = []
    measure(calls.append, ["a", "b"], n_requests=10, warmup=3)
    assert len(calls) == 13


def test_measure_without_payloads_returns_an_empty_block():
    assert measure(lambda p: p, [], n_requests=5)["p50_ms"] is None


# ── Report renderer ───────────────────────────────────────────────────────────
def test_fmt_renders_missing_values_as_a_dash():
    assert fmt(None) == "—"
    assert fmt(0.123456) == "0.123"
    assert fmt("soft") == "soft"


def test_fmt_pct_is_signed():
    assert fmt_pct(12.345) == "+12.3%"
    assert fmt_pct(-5.0) == "-5.0%"
    assert fmt_pct(None) == "—"


def _task_block():
    metrics = {
        "accuracy": 0.9, "balanced_accuracy": 0.8, "precision": 0.7, "recall": 0.6,
        "f1": 0.65, "macro_f1": 0.75, "f1_negative_class": 0.85,
        "f1_positive_class": 0.65, "mcc": 0.5, "roc_auc": 0.88, "pr_auc": 0.6,
        "brier": 0.1, "ece": 0.05,
        "confusion_matrix": {"tn": 10, "fp": 2, "fn": 3, "tp": 5},
        "support": {"n": 20, "positives": 8, "negatives": 12},
    }
    return {
        "dataset": {
            "name": "Test set", "rows_total": 20, "positives": 8,
            "positive_rate": 0.4, "n_features": 3, "train_rows": 16,
            "test_rows": 4, "train_positive_rate": 0.4, "test_positive_rate": 0.4,
        },
        "protocol": {"split": "stratified 80/20", "seed": 1,
                     "leakage_controls": ["fitted on train only"]},
        "model": {"name": "Model", "config": {"threshold": 0.5}, "test": metrics},
        "baselines": {"Majority class": {"description": "d", "test": metrics}},
        "lift_percent": {m: {"Majority class": 10.0} for m in
                         ("f1", "pr_auc", "recall", "precision", "mcc", "macro_f1")},
        "sweeps": {"selected_on": "validation", "grid": [{"C": 1}],
                   "selected": {"C": 1, "val_f1": 0.5}},
    }


def test_render_produces_a_report_with_both_tasks():
    results = {
        "metadata": {"generated_at": "now", "seed": 1, "python": "3.11",
                     "scikit_learn": "1.2.2", "pandas": "2.0.3", "numpy": "1.24.3"},
        "tasks": {"fraud": _task_block(), "churn": _task_block()},
        "latency": {"fraud": {"POST /x": {"p50_ms": 1.0, "p95_ms": 2.0, "p99_ms": 3.0,
                                          "mean_ms": 1.5, "throughput_rps": 666.0}},
                    "churn": {}},
        "caveats": ["a caveat"],
    }
    markdown = render(results)

    assert "# Evaluation Report" in markdown
    assert "E-commerce fraud detection" in markdown
    assert "Telecom churn prediction" in markdown
    assert "Accuracy<br/>(= micro-F1)" in markdown
    assert "a caveat" in markdown
    assert "Majority class *(baseline)*" in markdown
    assert "666 req/s" in markdown


def test_render_marks_unmeasured_latency():
    results = {
        "metadata": {"generated_at": "now", "seed": 1, "python": "3.11",
                     "scikit_learn": "1.2.2", "pandas": "2.0.3", "numpy": "1.24.3"},
        "tasks": {"fraud": _task_block(), "churn": _task_block()},
        "latency": {},
        "caveats": ["c"],
    }
    assert "_Not measured in this run._" in render(results)


def _render_task(task):
    results = {
        "metadata": {"generated_at": "now", "seed": 1, "python": "3.11",
                     "scikit_learn": "1.2.2", "pandas": "2.0.3", "numpy": "1.24.3"},
        "tasks": {"fraud": task, "churn": _task_block()},
        "latency": {},
        "caveats": ["c"],
    }
    return render(results)


def test_render_shows_the_served_operating_point():
    task = _task_block()
    task["model"]["config"] = {
        "threshold": 0.3, "tuned_threshold": 0.3,
        "threshold_still_optimal_on_validation": True,
    }
    task["model"]["test_at_default_threshold"] = task["model"]["test"]
    markdown = _render_task(task)

    assert "#### Operating point" in markdown
    assert "0.5 (library default)" in markdown
    assert "still matches the evidence behind it" in markdown


def test_render_warns_when_the_served_threshold_drifted():
    """If a rerun finds a different optimum, the report has to say so."""
    task = _task_block()
    task["model"]["config"] = {
        "threshold": 0.3, "tuned_threshold": 0.45,
        "threshold_still_optimal_on_validation": False,
    }
    task["model"]["test_at_default_threshold"] = task["model"]["test"]
    markdown = _render_task(task)

    assert "no longer matches the served constant" in markdown
    assert "0.45" in markdown


def test_render_includes_the_leakage_diagnostic():
    task = _task_block()
    task["diagnostics"] = {
        "whole_table_aggregation": {
            "description": "aggregates fitted on the full table",
            "metrics": task["model"]["test"],
        }
    }
    markdown = _render_task(task)

    assert "#### Leakage diagnostic" in markdown
    assert "its own future" in markdown


def test_render_includes_the_member_breakdown():
    task = _task_block()
    task["model"]["config"]["kind"] = "gradient_boosting"
    task["members"] = {
        "gb": task["model"]["test"],
        "ada": task["model"]["test"],
        "ensemble (all five, soft)": task["model"]["test"],
    }
    markdown = _render_task(task)

    assert "Does the ensemble earn its complexity?" in markdown
    assert "**Gradient Boosting alone (served)**" in markdown
    assert "AdaBoost alone" in markdown


def test_render_marks_the_ensemble_as_served_when_it_wins():
    task = _task_block()
    task["model"]["config"]["kind"] = "ensemble"
    task["members"] = {"ensemble (all five, soft)": task["model"]["test"]}
    assert "**ensemble (all five, soft) (served)**" in _render_task(task)


def test_sweep_block_names_the_selection_metric():
    task = _task_block()
    task["sweeps"]["selection_metric"] = "val_pr_auc"
    assert "ranked by `val_pr_auc`" in _render_task(task)


# ── Verdict ───────────────────────────────────────────────────────────────────
def _task_with_rival(model_f1, model_auc, rival_f1, rival_auc):
    task = _task_block()
    task["model"]["test"] = {**task["model"]["test"], "f1": model_f1, "pr_auc": model_auc}
    rival = {**task["model"]["test"], "f1": rival_f1, "pr_auc": rival_auc}
    task["baselines"] = {
        "Majority class": {"description": "d", "test": task["model"]["test"]},
        "Repeat-device rule": {"description": "d", "test": rival},
    }
    task["lift_percent"] = {
        m: {"Majority class": 1.0, "Repeat-device rule": 1.0}
        for m in ("f1", "pr_auc", "recall", "precision", "mcc", "macro_f1")
    }
    return task


def test_verdict_claims_a_win_only_when_the_model_wins_both():
    markdown = _render_task(_task_with_rival(0.70, 0.65, 0.60, 0.55))
    assert "beats the repeat-device rule on both" in markdown


def test_verdict_is_honest_when_the_rule_matches_on_f1():
    """The fraud model loses to a one-line rule on F1; the report must say so."""
    markdown = _render_task(_task_with_rival(0.667, 0.620, 0.678, 0.529))
    assert "is as good as the model" in markdown
    assert "earns its place on ranking quality" in markdown


def test_verdict_concedes_when_the_rule_wins_outright():
    markdown = _render_task(_task_with_rival(0.50, 0.40, 0.68, 0.53))
    assert "does not beat the repeat-device rule" in markdown
    assert "simpler rule is the better choice" in markdown


def test_verdict_is_empty_without_a_rule_baseline():
    task = _task_block()
    task["baselines"] = {"Majority class": {"description": "d", "test": task["model"]["test"]}}
    task["lift_percent"] = {m: {"Majority class": 1.0} for m in
                            ("f1", "pr_auc", "recall", "precision", "mcc", "macro_f1")}
    assert "Verdict:" not in _render_task(task)
