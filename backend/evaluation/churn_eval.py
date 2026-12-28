"""
Offline evaluation of the telecom churn ensemble.

Protocol
--------
1. Row-wise cleaning of the Telco export (no fitted statistics).
2. Stratified 70/30 train/test split.
3. Carve a stratified validation fold out of train; voting mode, SMOTE and the
   decision threshold are chosen there.
4. Fit the encoders on the training fold, SMOTE the training fold only, refit
   the selected configuration.
5. Score once on the test fold, alongside the baselines and alongside each of
   the ensemble's five members on their own — so the report can say whether the
   ensemble earns its complexity.
"""
import numpy as np
from sklearn.base import clone
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import train_test_split

from backend.evaluation.baselines import build_baselines, predict_with_scores
from backend.evaluation.metrics import classification_metrics, relative_lift
from backend.features import (CHURN_DECISION_THRESHOLD, CHURN_FEATURE_ORDER,
                              CHURN_TARGET)
from backend.ml.train_churn import (build_members, build_model, clean_data,
                                    encode, fit_encoders, load_data, resample)

#: Candidate model families. ``gradient_boosting`` is a single estimator;
#: ``ensemble`` is the five-member voting classifier.
KIND_GRID = ["gradient_boosting", "ensemble"]
VOTING_GRID = ["hard", "soft"]
SMOTE_GRID = [True, False]
THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)

#: Validation metric the winning configuration is chosen by.
#:
#: F1 at each configuration's own best threshold, matching
#: ``backend/evaluation/fraud_eval.py``: the endpoint returns a hard verdict
#: that routes a customer into a retention campaign, so what matters is how
#: good that verdict is once the cut-off has been placed, not how the model
#: scores at an arbitrary default. The threshold is tuned per configuration on
#: the same validation fold, so the comparison stays fair across families.
#:
#: A configuration that cannot produce probabilities — hard voting — is
#: measured and reported but cannot win, because it can neither be threshold
#: tuned nor return the confidence the endpoint promises.
SELECTION_METRIC = "val_f1_at_best_threshold"

#: The trivial heuristic the model has to beat. Month-to-month contracts are
#: the single best-known churn signal in this dataset.
RULE_COLUMN = "Contract_MonthToMonth"
RULE_THRESHOLD = 0.5
RULE_LABEL = "Month-to-month rule"


def _xy(frame):
    return frame[CHURN_FEATURE_ORDER], frame[CHURN_TARGET]


def _export(model, metadata, model_path, metadata_path):
    """Persist the scored ensemble and its dropdown metadata."""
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


def _fit(x_train, y_train, kind, voting, use_smote, seed):
    if use_smote:
        x_train, y_train = resample(x_train, y_train, random_state=seed)
    model = build_model(kind=kind, voting=voting, random_state=seed)
    model.fit(x_train, y_train)
    return model


def dataset_profile(cleaned, encoded, train_raw, test_raw):
    positives = int((encoded[CHURN_TARGET] == 1).sum())
    return {
        "name": "Telco customer churn (WA_Fn-UseC_-Telco-Customer-Churn.xls)",
        "rows_total": int(len(encoded)),
        "positives": positives,
        "positive_rate": float(positives / len(encoded)),
        "n_features": len(CHURN_FEATURE_ORDER),
        "train_rows": int(len(train_raw)),
        "test_rows": int(len(test_raw)),
        "train_positive_rate": float((train_raw[CHURN_TARGET] == "Yes").mean()),
        "test_positive_rate": float((test_raw[CHURN_TARGET] == "Yes").mean()),
    }


def run_sweeps(train_raw, seed):
    """Choose voting mode, SMOTE and threshold on a validation carve-out."""
    inner_train, val_raw = train_test_split(
        train_raw, test_size=0.2, random_state=seed, stratify=train_raw[CHURN_TARGET]
    )
    encoders = fit_encoders(inner_train)
    x_tr, y_tr = _xy(encode(inner_train, encoders))
    x_val, y_val = _xy(encode(val_raw, encoders))

    grid = []
    best = None
    for kind in KIND_GRID:
        # Voting mode only means something for the ensemble.
        votings = VOTING_GRID if kind == "ensemble" else ["soft"]
        for voting in votings:
            for use_smote in SMOTE_GRID:
                model = _fit(x_tr, y_tr, kind, voting, use_smote, seed)
                pred = model.predict(x_val)
                prob = (
                    model.predict_proba(x_val)[:, 1]
                    if hasattr(model, "predict_proba") and voting != "hard"
                    else None
                )
                row = {
                    "kind": kind,
                    "voting": voting if kind == "ensemble" else None,
                    "smote": use_smote,
                    "val_f1": float(f1_score(y_val, pred, zero_division=0)),
                    "val_macro_f1": float(f1_score(y_val, pred, average="macro", zero_division=0)),
                    "val_pr_auc": None,
                    "best_threshold": None,
                    "val_f1_at_best_threshold": None,
                    "eligible": prob is not None,
                }
                if prob is not None:
                    row["val_pr_auc"] = float(average_precision_score(y_val, prob))
                    scored = [
                        (float(f1_score(y_val, (prob >= t).astype(int), zero_division=0)), float(t))
                        for t in THRESHOLD_GRID
                    ]
                    best_f1, best_t = max(scored)
                    row["best_threshold"] = best_t
                    row["val_f1_at_best_threshold"] = best_f1
                grid.append(row)
                if row["eligible"] and (
                    best is None or row[SELECTION_METRIC] > best[SELECTION_METRIC]
                ):
                    best = row

    return {
        "selected_on": "validation fold (20% of train), test fold untouched",
        "selection_metric": SELECTION_METRIC,
        "grid": grid,
        "selected": best,
    }


def member_breakdown(x_train, y_train, x_test, y_test, use_smote, seed):
    """Score each candidate member alone, plus the full ensemble.

    This is what answers "does the ensemble earn its complexity?" — and in
    this dataset it does not: gradient boosting on its own matches or beats the
    five-member vote on every threshold-free metric.
    """
    if use_smote:
        x_train, y_train = resample(x_train, y_train, random_state=seed)

    members = {}
    for name, estimator in build_members(random_state=seed):
        fitted = clone(estimator).fit(x_train, y_train)
        labels, scores = predict_with_scores(fitted, x_test)
        members[name] = classification_metrics(y_test, labels, scores)

    ensemble = build_model(kind="ensemble", voting="soft", random_state=seed)
    ensemble.fit(x_train, y_train)
    labels, scores = predict_with_scores(ensemble, x_test)
    members["ensemble (all five, soft)"] = classification_metrics(y_test, labels, scores)
    return members


def evaluate(data_path, seed=42, test_size=0.30,
             export_model_path=None, export_metadata_path=None):
    """Run the full churn evaluation and return a results block.

    When export paths are given, the very ensemble that was just scored is
    written to disk, so the served artifact and the reported numbers describe
    the same object.
    """
    cleaned = clean_data(load_data(data_path))
    if CHURN_TARGET not in cleaned.columns:
        raise ValueError("Churn column missing from data after preprocessing")

    train_raw, test_raw = train_test_split(
        cleaned, test_size=test_size, random_state=seed, stratify=cleaned[CHURN_TARGET]
    )

    sweeps = run_sweeps(train_raw, seed)
    selected = sweeps["selected"]

    encoders = fit_encoders(train_raw)
    x_train, y_train = _xy(encode(train_raw, encoders))
    x_test, y_test = _xy(encode(test_raw, encoders))

    model = _fit(
        x_train, y_train, selected["kind"], selected["voting"], selected["smote"], seed
    )
    labels, scores = predict_with_scores(model, x_test)

    names = {
        "gradient_boosting": "Gradient Boosting (50 estimators)",
        "ensemble": "Five-member voting ensemble (GB, AdaBoost, LR, Decision Tree, Random Forest)",
    }
    # Headline numbers at the threshold the API serves, not at predict()'s 0.5.
    served = CHURN_DECISION_THRESHOLD
    tuned = selected["best_threshold"]
    if scores is not None:
        served_labels = (scores >= served).astype(int)
        default_labels = (scores >= 0.5).astype(int)
    else:
        served_labels = default_labels = labels

    model_block = {
        "name": names[selected["kind"]],
        "config": {
            "kind": selected["kind"],
            "voting": selected["voting"],
            "smote": selected["smote"],
            "threshold": served,
            "tuned_threshold": tuned,
            "threshold_still_optimal_on_validation": (
                tuned is not None and abs(tuned - served) < 1e-9
            ),
        },
        "test": classification_metrics(y_test, served_labels, scores),
        "test_at_default_threshold": classification_metrics(
            y_test, default_labels, scores
        ),
    }

    encoded_all = encode(cleaned, encoders)
    if export_model_path and export_metadata_path:
        _export(model, encoded_all, export_model_path, export_metadata_path)

    baselines = {}
    for label, spec in build_baselines(
        seed, RULE_COLUMN, RULE_THRESHOLD, RULE_LABEL
    ).items():
        estimator = spec["estimator"].fit(x_train, y_train)
        b_labels, b_scores = predict_with_scores(estimator, x_test)
        baselines[label] = {
            "description": spec["description"],
            "test": classification_metrics(y_test, b_labels, b_scores),
        }

    lift = {
        metric: {
            label: relative_lift(model_block["test"][metric], block["test"][metric])
            for label, block in baselines.items()
        }
        for metric in ("f1", "pr_auc", "recall", "precision", "mcc", "macro_f1")
    }

    return {
        "dataset": dataset_profile(cleaned, encoded_all, train_raw, test_raw),
        "protocol": {
            "split": f"stratified {int((1 - test_size) * 100)}/{int(test_size * 100)} train/test",
            "seed": seed,
            "leakage_controls": [
                "label and one-hot encoders fitted on the training fold only",
                "SMOTE applied to the training fold only, after the split",
                "voting mode, SMOTE and threshold selected on a validation carve-out of train",
            ],
        },
        "model": model_block,
        "baselines": baselines,
        "lift_percent": lift,
        "sweeps": sweeps,
        "members": member_breakdown(
            x_train, y_train, x_test, y_test, selected["smote"], seed
        ),
    }
