"""
Regression tests for the feature contracts.

The churn serving path used to keep a second, hand-written copy of the feature
order in ``backend/services.py`` with ``Contract_MonthToMonth`` and
``Contract_One_year`` transposed relative to the training frame. Every churn
request therefore scored the month-to-month flag with the one-year
coefficient. These tests fail against that code.
"""
import pickle

import pytest

from backend import services
from backend.config import MODELS_DIR
from backend.features import (CHURN_FEATURE_ORDER,
                              ECOMMERCE_CATEGORICAL_COLUMNS,
                              ECOMMERCE_CATEGORICAL_INDICES,
                              ECOMMERCE_FEATURE_ORDER)


def test_services_reuses_the_shared_churn_contract():
    """Serving must not define its own copy of the feature order."""
    assert services.CHURN_FEATURE_ORDER is CHURN_FEATURE_ORDER


def test_services_reuses_the_shared_ecommerce_contract():
    assert services.ECOMMERCE_COLUMNS is ECOMMERCE_FEATURE_ORDER


def test_contract_order_matches_persisted_churn_training_frame():
    """The served order must match the frame the ensemble was fitted on.

    This is the assertion that pins the transposition bug: the shipped
    ``df.pkl`` lists Contract_MonthToMonth before Contract_One_year, and the
    old serving order listed them the other way round.
    """
    df_path = MODELS_DIR / "churn" / "df.pkl"
    if not df_path.exists():
        pytest.skip("churn metadata artifact not built")

    with open(df_path, "rb") as f:
        frame = pickle.load(f)

    trained_order = [c for c in frame.columns if c != "Churn"]
    assert trained_order == CHURN_FEATURE_ORDER


def test_contract_order_matches_persisted_fraud_model():
    """The served order must match the pipeline's own fitted feature names."""
    model_path = MODELS_DIR / "ecommerce" / "model.pkl"
    if not model_path.exists():
        pytest.skip("fraud model artifact not built")

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    assert list(model.feature_names_in_) == ECOMMERCE_FEATURE_ORDER


def test_contract_month_to_month_precedes_one_year():
    """Explicit guard on the two columns that were transposed."""
    assert CHURN_FEATURE_ORDER.index("Contract_MonthToMonth") < CHURN_FEATURE_ORDER.index(
        "Contract_One_year"
    )


def test_categorical_indices_point_at_categorical_columns():
    """The fitted ColumnTransformer selects by position, not by name."""
    assert ECOMMERCE_CATEGORICAL_COLUMNS == [
        ECOMMERCE_FEATURE_ORDER[i] for i in ECOMMERCE_CATEGORICAL_INDICES
    ]
    assert ECOMMERCE_CATEGORICAL_COLUMNS == [
        "source", "browser", "sex", "country_name",
        "signup_day_name", "purchase_day_name",
    ]


def test_feature_orders_have_no_duplicates():
    assert len(set(CHURN_FEATURE_ORDER)) == len(CHURN_FEATURE_ORDER)
    assert len(set(ECOMMERCE_FEATURE_ORDER)) == len(ECOMMERCE_FEATURE_ORDER)
