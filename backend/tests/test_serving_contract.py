"""
Regression tests for the serving decision rules.

Each test here fails against the code as it stood before the offline
evaluation: the services ran inference twice per request, decided at
scikit-learn's implicit 0.5 cut-off, and returned no confidence for churn.
"""
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from backend.features import CHURN_DECISION_THRESHOLD, FRAUD_DECISION_THRESHOLD
from backend.tests.test_services import make_churn_request, make_ecommerce_request


def _model(positive_probability):
    model = MagicMock()
    p = positive_probability
    model.predict_proba.return_value = np.array([[1.0 - p, p]])
    model.predict.return_value = np.array([int(p >= 0.5)])
    return model


# ── One inference pass per request ────────────────────────────────────────────
def test_fraud_service_runs_inference_once():
    """predict() plus predict_proba() ran the whole pipeline twice."""
    model = _model(0.9)
    with patch("backend.model_loader.ecommerce_model", model), \
         patch("backend.database.log_ecommerce_prediction"):
        from backend.services import predict_ecommerce_fraud
        predict_ecommerce_fraud(make_ecommerce_request())

    assert model.predict_proba.call_count == 1
    assert model.predict.call_count == 0


def test_churn_service_runs_inference_once():
    """The five-member ensemble used to be evaluated twice per request."""
    model = _model(0.9)
    with patch("backend.model_loader.churn_classifier", model), \
         patch("backend.database.log_churn_prediction"):
        from backend.services import predict_telecom_churn
        predict_telecom_churn(make_churn_request())

    assert model.predict_proba.call_count == 1
    assert model.predict.call_count == 0


# ── Validated decision thresholds ─────────────────────────────────────────────
@pytest.mark.parametrize("probability, expected", [
    (FRAUD_DECISION_THRESHOLD - 0.01, 0),
    (FRAUD_DECISION_THRESHOLD, 1),
    (FRAUD_DECISION_THRESHOLD + 0.01, 1),
])
def test_fraud_decision_uses_the_validated_threshold(probability, expected):
    """A score between the served threshold and 0.5 must still be flagged."""
    with patch("backend.model_loader.ecommerce_model", _model(probability)), \
         patch("backend.database.log_ecommerce_prediction"):
        from backend.services import predict_ecommerce_fraud
        result = predict_ecommerce_fraud(make_ecommerce_request())

    assert result.prediction == expected


def test_fraud_threshold_is_below_the_library_default():
    """The whole point of the constant is that it is not 0.5."""
    assert 0.0 < FRAUD_DECISION_THRESHOLD < 0.5


@pytest.mark.parametrize("probability, expected", [
    (CHURN_DECISION_THRESHOLD - 0.01, 0),
    (CHURN_DECISION_THRESHOLD, 1),
    (CHURN_DECISION_THRESHOLD + 0.01, 1),
])
def test_churn_decision_uses_the_validated_threshold(probability, expected):
    with patch("backend.model_loader.churn_classifier", _model(probability)), \
         patch("backend.database.log_churn_prediction"):
        from backend.services import predict_telecom_churn
        result = predict_telecom_churn(make_churn_request())

    assert result.predict_churn == expected


def test_churn_threshold_is_below_the_library_default():
    assert 0.0 < CHURN_DECISION_THRESHOLD < 0.5


# ── Churn confidence ──────────────────────────────────────────────────────────
def test_churn_response_reports_a_confidence():
    """The UI claims to show how confident the model is; hard voting could not."""
    with patch("backend.model_loader.churn_classifier", _model(0.73)), \
         patch("backend.database.log_churn_prediction"):
        from backend.services import predict_telecom_churn
        result = predict_telecom_churn(make_churn_request())

    assert result.churn_prob == 73.0
    assert result.retain_prob == 27.0
    assert round(result.churn_prob + result.retain_prob, 1) == 100.0


def test_churn_confidence_is_persisted():
    """The audit log has to record the confidence, not just the verdict."""
    with patch("backend.model_loader.churn_classifier", _model(0.73)), \
         patch("backend.services.log_churn_prediction") as log:
        from backend.services import predict_telecom_churn
        predict_telecom_churn(make_churn_request())

    assert log.call_args.args[1] == 1
    assert log.call_args.args[2] == 73.0


def test_churn_falls_back_to_predict_for_a_hard_voting_model():
    """A hard-voting artifact has no probabilities but must still answer."""
    model = MagicMock(spec=["predict"])
    model.predict.return_value = np.array([1])

    with patch("backend.model_loader.churn_classifier", model), \
         patch("backend.database.log_churn_prediction"):
        from backend.services import predict_telecom_churn
        result = predict_telecom_churn(make_churn_request())

    assert result.predict_churn == 1
    assert result.churn_prob is None
    assert result.retain_prob is None


def test_churn_handles_a_raising_predict_proba():
    model = MagicMock()
    model.predict_proba.side_effect = NotImplementedError("hard voting")
    model.predict.return_value = np.array([0])

    with patch("backend.model_loader.churn_classifier", model), \
         patch("backend.database.log_churn_prediction"):
        from backend.services import predict_telecom_churn
        result = predict_telecom_churn(make_churn_request())

    assert result.predict_churn == 0
    assert result.churn_prob is None
