"""
Business logic / prediction services for all ML models.
"""
import numpy as np
import pandas as pd
from fastapi import HTTPException

from backend import model_loader
from backend.database import log_ecommerce_prediction, log_churn_prediction
from backend.features import (
    CHURN_DECISION_THRESHOLD,
    CHURN_FEATURE_ORDER,
    ECOMMERCE_FEATURE_ORDER,
    FRAUD_DECISION_THRESHOLD,
)
from backend.logger import get_logger
from backend.schemas import (
    EcommerceFraudRequest,
    EcommerceFraudResponse,
    TelecomChurnRequest,
    TelecomChurnResponse,
)

logger = get_logger(__name__)

# Both orders come from backend.features, which is also what training builds its
# design matrix from. Restating them here is how the churn path previously ended
# up feeding Contract_MonthToMonth into the Contract_One_year coefficient.
ECOMMERCE_COLUMNS = ECOMMERCE_FEATURE_ORDER


def predict_ecommerce_fraud(request: EcommerceFraudRequest) -> EcommerceFraudResponse:
    """Run the e-commerce fraud prediction pipeline."""
    if model_loader.ecommerce_model is None:
        raise HTTPException(status_code=503, detail="E-commerce model is not available. Check server logs.")

    try:
        query = pd.DataFrame([[
            request.source, request.browser, request.sex, request.age, request.country_name,
            request.n_device_occur, request.signup_month, request.signup_day, request.signup_day_name,
            request.purchase_month, request.purchase_day, request.purchase_day_name, request.purchase_over_time,
        ]], columns=ECOMMERCE_COLUMNS)

        # One inference pass, not two: the verdict is read off the same
        # probability vector the response reports. Calling predict() and then
        # predict_proba() ran the whole pipeline twice per request.
        #
        # The cut-off is the validated FRAUD_DECISION_THRESHOLD rather than
        # predict()'s implicit 0.5, which missed half of all fraud.
        proba = model_loader.ecommerce_model.predict_proba(query)[0]
        prediction = int(proba[1] >= FRAUD_DECISION_THRESHOLD)
        fraud_prob = round(float(proba[1]) * 100, 1)
        legit_prob = round(float(proba[0]) * 100, 1)

        log_ecommerce_prediction(request.model_dump(), prediction, fraud_prob, legit_prob)
        logger.info(f"E-commerce prediction: {prediction} | fraud_prob={fraud_prob}%")

        return EcommerceFraudResponse(prediction=prediction, fraud_prob=fraud_prob, legit_prob=legit_prob)

    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"E-commerce prediction error: {exc}", exc_info=True)
        raise HTTPException(status_code=422, detail=f"Prediction failed: {exc}")


def predict_telecom_churn(request: TelecomChurnRequest) -> TelecomChurnResponse:
    """Run the telecom churn prediction pipeline."""
    if model_loader.churn_classifier is None:
        raise HTTPException(status_code=503, detail="Churn model is not available. Check server logs.")

    try:
        features = np.array([getattr(request, col) for col in CHURN_FEATURE_ORDER], dtype=float).reshape(1, -1)

        classifier = model_loader.churn_classifier

        # A soft-voting ensemble averages its members' probabilities and can
        # report a confidence; a hard-voting one only has a majority vote. When
        # probabilities are available the label is their argmax, so the whole
        # ensemble runs once per request rather than once for predict() and
        # again for predict_proba().
        churn_prob = retain_prob = None
        proba = None
        if hasattr(classifier, "predict_proba"):
            try:
                proba = classifier.predict_proba(features)[0]
            except (AttributeError, NotImplementedError, ValueError):
                proba = None

        if proba is not None:
            prediction = int(proba[1] >= CHURN_DECISION_THRESHOLD)
            churn_prob = round(float(proba[1]) * 100, 1)
            retain_prob = round(float(proba[0]) * 100, 1)
        else:
            prediction = int(classifier.predict(features)[0])

        log_churn_prediction(request.model_dump(), prediction, churn_prob)
        logger.info(f"Churn prediction: {prediction} | churn_prob={churn_prob}%")

        return TelecomChurnResponse(
            predict_churn=prediction, churn_prob=churn_prob, retain_prob=retain_prob
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Churn prediction error: {exc}", exc_info=True)
        raise HTTPException(status_code=422, detail=f"Prediction failed: {exc}")


def get_ecommerce_dropdowns() -> dict:
    """Return dropdown options for the e-commerce fraud form."""
    if model_loader.ecommerce_raw_data is None:
        raise HTTPException(status_code=503, detail="E-commerce data not available.")

    data = model_loader.ecommerce_raw_data
    return {
        "sources": sorted(data["source"].unique().tolist()),
        "browsers": sorted(data["browser"].unique().tolist()),
        "sexs": sorted(data["sex"].unique().tolist()),
        "country_names": sorted(data["country_name"].unique().tolist()),
        "signup_day_names": sorted(data["signup_day_name"].unique().tolist()),
        "purchase_day_names": sorted(data["purchase_day_name"].unique().tolist()),
        "months": [
            {"value": 1, "label": "January"}, {"value": 2, "label": "February"},
            {"value": 3, "label": "March"}, {"value": 4, "label": "April"},
            {"value": 5, "label": "May"}, {"value": 6, "label": "June"},
            {"value": 7, "label": "July"}, {"value": 8, "label": "August"},
            {"value": 9, "label": "September"}, {"value": 10, "label": "October"},
            {"value": 11, "label": "November"}, {"value": 12, "label": "December"},
        ],
        "days": list(range(1, 32)),
    }


def get_churn_dropdowns() -> dict:
    """Return dropdown options for the telecom churn form."""
    if model_loader.churn_df is None:
        raise HTTPException(status_code=503, detail="Churn data not available.")

    df = model_loader.churn_df
    categorical_cols = [
        "SeniorCitizen", "Dependents", "Contract_MonthToMonth", "Contract_One_year",
        "Contract_Two_year", "tenure_bin_New", "tenure_bin_Mid", "tenure_bin_Long",
        "InternetService_Fiber_optic", "OnlineSecurity", "TechSupport",
        "PaymentMethod_Electronic_check", "PaperlessBilling",
    ]
    return {col: sorted(df[col].unique().tolist()) for col in categorical_cols}
