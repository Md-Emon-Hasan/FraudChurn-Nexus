"""
Offline evaluation of the e-commerce fraud classifier.

Protocol
--------
1. Build row-wise features from the raw CSVs (no fitted statistics yet).
2. Stratified 80/20 train/test split.
3. Carve a stratified validation fold out of the training fold; every
   hyper-parameter and the decision threshold are chosen on validation only.
4. Fit the device/IP/latency aggregates on the training rows that remain, then
   refit the selected configuration on the full training fold.
5. Score once on the test fold, alongside the baselines.

The test fold is never used to fit a transformer, choose a threshold or select
a hyper-parameter.
"""
import numpy as np
from sklearn.model_selection import train_test_split

from backend.evaluation.baselines import build_baselines, predict_with_scores
from backend.evaluation.metrics import classification_metrics, relative_lift
from backend.features import (ECOMMERCE_FEATURE_ORDER, ECOMMERCE_TARGET,
                              FRAUD_DECISION_THRESHOLD)
from backend.ml.train_ecommerce import (apply_aggregates, build_pipeline,
                                        fit_aggregates, load_data,
                                        prepare_dataset, split_dataset)

#: Hyper-parameter grid searched on the validation fold.
#:
#: The regularisation strength is sampled at two points rather than four: an
#: earlier run measured C at 0.01, 0.1, 1.0 and 10.0 and found validation F1
#: identical to four decimal places across the whole range, so the extra fits
#: bought nothing. How the numeric columns are preprocessed turned out to
#: matter far more — see ``build_numeric_transformer``.
C_GRID = [0.1, 1.0]
CLASS_WEIGHT_GRID = [None, "balanced"]
NUMERIC_TRANSFORM_GRID = ["passthrough", "standard", "log_standard"]
THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)

#: Validation metric the winning configuration is chosen by.
#:
#: F1 at each configuration's own best threshold: the endpoint returns a hard
#: verdict that routes a transaction into a review queue, so the quantity
#: worth optimising is how good that verdict is once the cut-off has been
#: placed — not how the model scores at an arbitrary default. The churn
#: evaluation uses the same criterion.
SELECTION_METRIC = "val_f1_at_best_threshold"

#: The trivial heuristic the model has to beat: a device seen more than once.
RULE_COLUMN = "n_device_occur"
RULE_THRESHOLD = 1
RULE_LABEL = "Repeat-device rule"


def _xy(frame):
    return frame[ECOMMERCE_FEATURE_ORDER], frame[ECOMMERCE_TARGET]


def _export(model, metadata, model_path, metadata_path):
    """Persist the scored model and its dropdown metadata."""
    import os
    import pickle

    for path in (model_path, metadata_path):
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    with open(metadata_path, "wb") as f:
        pickle.dump(metadata, f)


def _best_threshold(y_true, y_prob):
    """Threshold maximising F1 on the validation fold."""
    from sklearn.metrics import f1_score

    scores = [
        (float(f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)), float(t))
        for t in THRESHOLD_GRID
    ]
    best_f1, best_t = max(scores)
    return best_t, best_f1, [{"threshold": t, "val_f1": s} for s, t in scores]


def dataset_profile(prepared, train_raw, test_raw):
    """Row counts, class balance and category cardinality of each fold."""
    positives = int((prepared[ECOMMERCE_TARGET] == 1).sum())
    return {
        "name": "E-commerce transactions (Fraud_Data.csv + IpAddress_to_Country.csv)",
        "rows_total": int(len(prepared)),
        "positives": positives,
        "positive_rate": float(positives / len(prepared)),
        "n_features": len(ECOMMERCE_FEATURE_ORDER),
        "train_rows": int(len(train_raw)),
        "test_rows": int(len(test_raw)),
        "train_positive_rate": float((train_raw[ECOMMERCE_TARGET] == 1).mean()),
        "test_positive_rate": float((test_raw[ECOMMERCE_TARGET] == 1).mean()),
        "distinct_countries": int(prepared["country_name"].nunique()),
        "distinct_devices": int(prepared["device_id"].nunique()),
    }


def run_sweeps(train_raw, seed):
    """Select C, class_weight and the decision threshold on a validation fold."""
    inner_train, val_raw = train_test_split(
        train_raw, test_size=0.2, random_state=seed,
        stratify=train_raw[ECOMMERCE_TARGET],
    )
    aggregates = fit_aggregates(inner_train)
    x_tr, y_tr = _xy(apply_aggregates(inner_train, aggregates))
    x_val, y_val = _xy(apply_aggregates(val_raw, aggregates))

    grid = []
    best = None
    for transform in NUMERIC_TRANSFORM_GRID:
        for C in C_GRID:
            for weight in CLASS_WEIGHT_GRID:
                pipe = build_pipeline(
                    C=C, class_weight=weight, random_state=seed,
                    numeric_transform=transform,
                )
                pipe.fit(x_tr, y_tr)
                prob = pipe.predict_proba(x_val)[:, 1]
                threshold, val_f1, _ = _best_threshold(y_val, prob)
                row = {
                    "numeric_transform": transform,
                    "C": C,
                    "class_weight": weight,
                    "best_threshold": threshold,
                    "val_f1_at_best_threshold": val_f1,
                    "val_f1_at_0.5": float(
                        classification_metrics(y_val, (prob >= 0.5).astype(int))["f1"]
                    ),
                    "val_pr_auc": classification_metrics(
                        y_val, (prob >= 0.5).astype(int), prob
                    )["pr_auc"],
                }
                grid.append(row)
                if best is None or row[SELECTION_METRIC] > best[SELECTION_METRIC]:
                    best = row

    # Threshold curve for the winning configuration, for the report.
    pipe = build_pipeline(
        C=best["C"], class_weight=best["class_weight"], random_state=seed,
        numeric_transform=best["numeric_transform"],
    )
    pipe.fit(x_tr, y_tr)
    _, _, curve = _best_threshold(y_val, pipe.predict_proba(x_val)[:, 1])

    return {
        "selected_on": "validation fold (20% of train), test fold untouched",
        "selection_metric": SELECTION_METRIC,
        "grid": grid,
        "selected": best,
        "threshold_curve": curve,
    }


def leakage_diagnostic(prepared, train_raw, test_raw, seed, config):
    """Quantify how much the original whole-table aggregation inflated scores.

    Fits the device/IP/latency statistics over the *entire* table — the way the
    original notebook did — and scores the same test rows. The gap against the
    headline number is the size of the leak.
    """
    leaky = fit_aggregates(prepared)
    x_tr, y_tr = _xy(apply_aggregates(train_raw, leaky))
    x_te, y_te = _xy(apply_aggregates(test_raw, leaky))

    pipe = build_pipeline(
        C=config["C"], class_weight=config["class_weight"], random_state=seed,
        numeric_transform=config["numeric_transform"],
    )
    pipe.fit(x_tr, y_tr)
    prob = pipe.predict_proba(x_te)[:, 1]
    return {
        "description": "aggregates fitted on the full table (original recipe) — "
                       "a transaction's own future device reuse leaks backwards",
        "metrics": classification_metrics(
            y_te, (prob >= FRAUD_DECISION_THRESHOLD).astype(int), prob
        ),
    }


def evaluate(fraud_path, ip_path, seed=59, test_size=0.20, run_diagnostics=True,
             export_model_path=None, export_metadata_path=None):
    """Run the full fraud evaluation and return a results block.

    When export paths are given, the very model that was just scored is written
    to disk, so the artifact the API serves is the artifact the report
    describes rather than a same-recipe rebuild.
    """
    fraud_data, ip_data = load_data(fraud_path, ip_path)
    prepared = prepare_dataset(fraud_data, ip_data)
    train_raw, test_raw = split_dataset(prepared, test_size=test_size, random_state=seed)

    sweeps = run_sweeps(train_raw, seed)
    selected = sweeps["selected"]

    aggregates = fit_aggregates(train_raw)
    train = apply_aggregates(train_raw, aggregates)
    test = apply_aggregates(test_raw, aggregates)
    x_train, y_train = _xy(train)
    x_test, y_test = _xy(test)

    model = build_pipeline(
        C=selected["C"], class_weight=selected["class_weight"], random_state=seed,
        numeric_transform=selected["numeric_transform"],
    )
    model.fit(x_train, y_train)
    prob = model.predict_proba(x_test)[:, 1]

    # The headline numbers are measured at the threshold the API actually
    # serves, so the report describes the deployed decision rule rather than
    # scikit-learn's implicit 0.5.
    served = FRAUD_DECISION_THRESHOLD
    tuned = selected["best_threshold"]
    model_block = {
        "name": "One-hot + Logistic Regression",
        "config": {
            "numeric_transform": selected["numeric_transform"],
            "C": selected["C"],
            "class_weight": selected["class_weight"],
            "threshold": served,
            "tuned_threshold": tuned,
            "threshold_still_optimal_on_validation": bool(
                abs(tuned - served) < 1e-9
            ),
        },
        "test": classification_metrics(y_test, (prob >= served).astype(int), prob),
        "test_at_default_threshold": classification_metrics(
            y_test, (prob >= 0.5).astype(int), prob
        ),
    }

    if export_model_path and export_metadata_path:
        _export(model, apply_aggregates(prepared, aggregates),
                export_model_path, export_metadata_path)

    baselines = {}
    for label, spec in build_baselines(
        seed, RULE_COLUMN, RULE_THRESHOLD, RULE_LABEL
    ).items():
        estimator = spec["estimator"].fit(x_train, y_train)
        labels, scores = predict_with_scores(estimator, x_test)
        baselines[label] = {
            "description": spec["description"],
            "test": classification_metrics(y_test, labels, scores),
        }

    lift = {
        metric: {
            label: relative_lift(model_block["test"][metric], block["test"][metric])
            for label, block in baselines.items()
        }
        for metric in ("f1", "pr_auc", "recall", "precision", "mcc", "macro_f1")
    }

    result = {
        "dataset": dataset_profile(prepared, train_raw, test_raw),
        "protocol": {
            "split": f"stratified {int((1 - test_size) * 100)}/{int(test_size * 100)} train/test",
            "seed": seed,
            "leakage_controls": [
                "device counts, per-IP spend totals and latency bin edges fitted on the training fold only",
                "unseen devices fall back to a count of 1; unseen IPs to the row's own purchase value",
                "hyper-parameters and decision threshold selected on a validation carve-out of train",
            ],
        },
        "model": model_block,
        "baselines": baselines,
        "lift_percent": lift,
        "sweeps": sweeps,
    }

    if run_diagnostics:
        result["diagnostics"] = {
            "whole_table_aggregation": leakage_diagnostic(
                prepared, train_raw, test_raw, seed, selected
            )
        }
    return result
