"""
Regression tests tying the training scripts to what the API serves.

``backend/ml/train_ecommerce.py`` used to build a twelve-column frame with no
``purchase_over_time`` and a different column order from the pipeline the API
loads. Retraining and deploying the result broke every fraud request with a
feature-count mismatch. ``test_retrained_fraud_model_is_servable`` is the test
that catches that: it trains a model with the real training entry point and
then pushes a request through the real service layer.

The churn artifacts were a worse case: they were pickled with a scikit-learn
far newer than the pin in ``requirements.txt`` and could not be unpickled at
all under the declared dependencies, so ``/api/churn/predict`` answered 503 on
any clean install. ``test_shipped_artifacts_load`` pins that.
"""
import pickle
from unittest.mock import patch

import pandas as pd
import pytest

from backend.config import MODELS_DIR
from backend.features import (
    CHURN_FEATURE_ORDER,
    ECOMMERCE_FEATURE_ORDER,
    ECOMMERCE_TARGET,
)
from backend.ml.train_churn import train_churn_model
from backend.ml.train_ecommerce import train_ecommerce_model
# Reusing the dataset fixtures defined alongside the training tests. Pytest
# resolves them by name, which flake8 reads as shadowing.
from backend.tests.test_ml import (  # noqa: F401
    mock_churn_data,
    mock_ecommerce_fraud_data,
    mock_ecommerce_ip_data,
)

# flake8: noqa: F811


@pytest.fixture
def trained_fraud_model(mock_ecommerce_fraud_data, mock_ecommerce_ip_data, tmp_path):
    frame = mock_ecommerce_fraud_data.copy()
    frame["class"] = [0, 1, 1]
    frame = pd.concat([frame] * 6, ignore_index=True)
    frame["user_id"] = range(len(frame))

    with patch("backend.ml.train_ecommerce.load_data",
               return_value=(frame, mock_ecommerce_ip_data)):
        model = train_ecommerce_model(
            "fraud.csv", "ip.csv",
            str(tmp_path / "model.pkl"), str(tmp_path / "raw_data.pkl"),
        )
    return model, tmp_path


def test_retrained_fraud_model_expects_the_served_feature_contract(trained_fraud_model):
    """The training script must emit exactly the columns the API assembles."""
    model, _ = trained_fraud_model
    assert list(model.feature_names_in_) == ECOMMERCE_FEATURE_ORDER
    assert model.n_features_in_ == len(ECOMMERCE_FEATURE_ORDER)


def test_retrained_fraud_model_is_servable(trained_fraud_model):
    """End to end: a freshly trained artifact must answer a real request.

    Against the old training script this raised a feature-count mismatch,
    because the script produced twelve columns and the API sent thirteen.
    """
    model, _ = trained_fraud_model
    from backend.services import predict_ecommerce_fraud
    from backend.tests.test_services import make_ecommerce_request

    with patch("backend.model_loader.ecommerce_model", model), \
         patch("backend.database.log_ecommerce_prediction"):
        result = predict_ecommerce_fraud(make_ecommerce_request())

    assert result.prediction in (0, 1)
    assert 0.0 <= result.fraud_prob <= 100.0


def test_retrained_fraud_metadata_carries_the_dropdown_columns(trained_fraud_model):
    """The dropdown endpoint reads its category lists out of this artifact."""
    _, tmp_path = trained_fraud_model
    with open(tmp_path / "raw_data.pkl", "rb") as f:
        metadata = pickle.load(f)

    assert list(metadata.columns) == ECOMMERCE_FEATURE_ORDER + [ECOMMERCE_TARGET]
    for column in ("source", "browser", "sex", "country_name",
                   "signup_day_name", "purchase_day_name"):
        assert metadata[column].nunique() >= 1


def test_retrained_churn_model_is_servable(mock_churn_data, tmp_path):
    frame = pd.concat([mock_churn_data] * 12, ignore_index=True)
    with patch("backend.ml.train_churn.load_data", return_value=frame):
        model = train_churn_model(
            "churn.csv", str(tmp_path / "classifier.pkl"), str(tmp_path / "df.pkl"),
        )

    from backend.services import predict_telecom_churn
    from backend.tests.test_services import make_churn_request

    with patch("backend.model_loader.churn_classifier", model), \
         patch("backend.database.log_churn_prediction"):
        result = predict_telecom_churn(make_churn_request())

    assert result.predict_churn in (0, 1)
    assert result.churn_prob is not None, "served churn model must expose a confidence"


def test_retrained_churn_metadata_matches_the_feature_contract(mock_churn_data, tmp_path):
    frame = pd.concat([mock_churn_data] * 12, ignore_index=True)
    with patch("backend.ml.train_churn.load_data", return_value=frame):
        train_churn_model(
            "churn.csv", str(tmp_path / "classifier.pkl"), str(tmp_path / "df.pkl"),
        )

    with open(tmp_path / "df.pkl", "rb") as f:
        metadata = pickle.load(f)

    assert [c for c in metadata.columns if c != "Churn"] == CHURN_FEATURE_ORDER


# ── Shipped artifacts ─────────────────────────────────────────────────────────
ARTIFACTS = [
    ("ecommerce", "model.pkl"),
    ("ecommerce", "raw_data.pkl"),
    ("churn", "classifier.pkl"),
    ("churn", "df.pkl"),
]


@pytest.mark.parametrize("folder, filename", ARTIFACTS)
def test_shipped_artifacts_load_under_the_pinned_dependencies(folder, filename):
    """The committed artifacts must unpickle with the declared dependencies.

    They previously could not: both were built with scikit-learn 1.6.1 while
    requirements.txt pins 1.2.2, so churn inference was dead on arrival for
    anyone who installed the project as documented.
    """
    path = MODELS_DIR / folder / filename
    if not path.exists():
        pytest.skip(f"{path.name} not built")

    with open(path, "rb") as f:
        assert pickle.load(f) is not None


def test_shipped_churn_model_can_report_a_confidence():
    path = MODELS_DIR / "churn" / "classifier.pkl"
    if not path.exists():
        pytest.skip("churn model not built")

    with open(path, "rb") as f:
        model = pickle.load(f)

    assert hasattr(model, "predict_proba")
    assert model.n_features_in_ == len(CHURN_FEATURE_ORDER)
