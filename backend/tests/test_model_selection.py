"""
Tests for the churn model-family builders and the prediction-log migration.
"""
import sqlite3

import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingClassifier, VotingClassifier

from backend.ml.train_churn import (
    build_classifier,
    build_members,
    build_model,
    resample,
)


def test_build_members_returns_the_five_candidates():
    names = [name for name, _ in build_members()]
    assert names == ["gb", "ada", "lr", "dt", "rfc"]


def test_build_model_defaults_to_the_served_single_estimator():
    """The API serves gradient boosting alone, not the voting ensemble."""
    assert isinstance(build_model(), GradientBoostingClassifier)


def test_build_model_can_still_build_the_ensemble():
    model = build_model(kind="ensemble", voting="soft")
    assert isinstance(model, VotingClassifier)
    assert model.voting == "soft"


def test_build_model_rejects_an_unknown_kind():
    with pytest.raises(ValueError, match="Unknown churn model kind"):
        build_model(kind="random_forest")


def test_build_classifier_honours_the_voting_mode():
    assert build_classifier(voting="hard").voting == "hard"


# ── Fraud numeric preprocessing ───────────────────────────────────────────────
def test_numeric_transform_passthrough_is_the_unscaled_pipeline():
    from backend.ml.train_ecommerce import build_numeric_transformer

    assert build_numeric_transformer("passthrough") == "passthrough"


def test_numeric_transform_standard_scales():
    from sklearn.preprocessing import StandardScaler

    from backend.ml.train_ecommerce import build_numeric_transformer

    assert isinstance(build_numeric_transformer("standard"), StandardScaler)


def test_numeric_transform_log_standard_compresses_then_scales():
    """The served default: log1p first, so the spend-velocity tail cannot
    dominate an L2 penalty applied uniformly across coefficients."""
    from backend.ml.train_ecommerce import build_numeric_transformer

    steps = [name for name, _ in build_numeric_transformer("log_standard").steps]
    assert steps == ["log", "scale"]


def test_numeric_transform_rejects_an_unknown_kind():
    from backend.ml.train_ecommerce import build_numeric_transformer

    with pytest.raises(ValueError, match="Unknown numeric transform"):
        build_numeric_transformer("minmax")


def test_scaled_pipeline_gives_the_device_feature_real_weight():
    """Regression for the defect the evaluation surfaced.

    Unscaled, an L2 penalty flattened the coefficient on n_device_occur — the
    feature most correlated with fraud — to roughly zero with the wrong sign,
    while age dominated. After scaling, a device seen many times must raise
    the fraud probability.
    """
    import numpy as np
    import pandas as pd

    from backend.features import ECOMMERCE_FEATURE_ORDER
    from backend.ml.train_ecommerce import build_pipeline

    rng = np.random.default_rng(0)
    n = 400
    repeat = rng.integers(0, 2, size=n)
    frame = pd.DataFrame({
        "source": ["SEO"] * n, "browser": ["Chrome"] * n, "sex": ["M"] * n,
        "age": rng.integers(18, 60, size=n),
        "country_name": ["United States"] * n,
        # Fraud is driven entirely by device reuse here.
        "n_device_occur": np.where(repeat, rng.integers(5, 15, size=n), 1),
        "signup_month": 1, "signup_day": 1, "signup_day_name": ["Monday"] * n,
        "purchase_month": 2, "purchase_day": 2, "purchase_day_name": ["Friday"] * n,
        "purchase_over_time": rng.uniform(900, 25000, size=n),
    })[ECOMMERCE_FEATURE_ORDER]

    model = build_pipeline(numeric_transform="log_standard").fit(frame, repeat)

    low = frame.iloc[[0]].copy()
    low["n_device_occur"] = 1
    high = low.copy()
    high["n_device_occur"] = 12

    assert model.predict_proba(high)[0, 1] > model.predict_proba(low)[0, 1]


def test_served_model_kind_exposes_probabilities():
    """A hard-voting ensemble cannot, which is why it is not what we serve."""
    assert hasattr(build_model(), "predict_proba")


def test_resample_balances_the_training_fold():
    x = pd.DataFrame({"a": list(range(20)), "b": list(range(20))})
    y = pd.Series([0] * 15 + [1] * 5)
    x_out, y_out = resample(x, y)
    assert y_out.value_counts().nunique() == 1
    assert len(x_out) > len(x)


def test_resample_sizes_k_neighbours_by_the_minority_class():
    """A large fold with a tiny minority class must not blow up.

    k_neighbors used to be derived from the total row count, so a fold of 200
    rows holding 3 positives asked SMOTE for 5 neighbours out of 3 and raised
    ``Expected n_neighbors <= n_samples``.
    """
    x = pd.DataFrame({"a": list(range(200)), "b": list(range(200))})
    y = pd.Series([0] * 197 + [1] * 3)

    _, y_out = resample(x, y)
    assert y_out.value_counts().nunique() == 1


def test_resample_handles_a_two_sample_minority_class():
    x = pd.DataFrame({"a": list(range(10)), "b": list(range(10))})
    y = pd.Series([0] * 8 + [1] * 2)
    _, y_out = resample(x, y)
    assert y_out.value_counts().nunique() == 1


# ── Prediction log migration ──────────────────────────────────────────────────
def test_init_db_adds_churn_prob_to_a_pre_existing_table(tmp_path, monkeypatch):
    """A database written before churn had a confidence must be migrated.

    CREATE TABLE IF NOT EXISTS silently leaves an old table alone, so without
    the explicit ALTER the first prediction after the upgrade fails.
    """
    from backend import database

    db_path = str(tmp_path / "legacy.db")
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE churn_predictions (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp     TEXT    NOT NULL,
            request_data  TEXT    NOT NULL,
            predict_churn INTEGER NOT NULL
        )
    """)
    conn.execute(
        "INSERT INTO churn_predictions (timestamp, request_data, predict_churn) "
        "VALUES ('2020-01-01', '{}', 1)"
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr(database, "DB_PATH", db_path)
    database.init_db()

    conn = sqlite3.connect(db_path)
    columns = {row[1] for row in conn.execute("PRAGMA table_info(churn_predictions)")}
    assert "churn_prob" in columns

    # The pre-existing row survives, with a null confidence.
    row = conn.execute("SELECT predict_churn, churn_prob FROM churn_predictions").fetchone()
    assert row == (1, None)
    conn.close()


def test_log_churn_prediction_persists_the_confidence(tmp_path, monkeypatch):
    from backend import database

    monkeypatch.setattr(database, "DB_PATH", str(tmp_path / "log.db"))
    database.init_db()
    database.log_churn_prediction({"a": 1}, 1, 73.5)

    conn = sqlite3.connect(str(tmp_path / "log.db"))
    row = conn.execute("SELECT predict_churn, churn_prob FROM churn_predictions").fetchone()
    conn.close()
    assert row == (1, 73.5)


def test_log_churn_prediction_accepts_a_missing_confidence(tmp_path, monkeypatch):
    from backend import database

    monkeypatch.setattr(database, "DB_PATH", str(tmp_path / "log.db"))
    database.init_db()
    database.log_churn_prediction({"a": 1}, 0)

    conn = sqlite3.connect(str(tmp_path / "log.db"))
    row = conn.execute("SELECT predict_churn, churn_prob FROM churn_predictions").fetchone()
    conn.close()
    assert row == (0, None)
