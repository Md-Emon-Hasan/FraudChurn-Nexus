"""
Feature contracts shared by training, evaluation and serving.

These lists are the single source of truth for the column order each model was
fitted with. Training builds its design matrix from them and the API builds its
inference vector from them, so the two cannot drift apart.

Historical note: the churn serving path used to keep its own hand-written copy
of ``CHURN_FEATURE_ORDER`` in ``backend/services.py`` with
``Contract_One_year`` and ``Contract_MonthToMonth`` transposed relative to the
training frame, which silently fed every request's month-to-month flag into the
one-year coefficient. ``backend/tests/test_features.py`` pins the order against
the persisted training frame so that regression cannot reappear.
"""

# ── E-commerce fraud ──────────────────────────────────────────────────────────
#: Column order the fraud pipeline is fitted on, and the order the API must
#: assemble a request in before calling ``predict``.
ECOMMERCE_FEATURE_ORDER = [
    "source",
    "browser",
    "sex",
    "age",
    "country_name",
    "n_device_occur",
    "signup_month",
    "signup_day",
    "signup_day_name",
    "purchase_month",
    "purchase_day",
    "purchase_day_name",
    "purchase_over_time",
]

#: Positional indices of the categorical columns inside
#: :data:`ECOMMERCE_FEATURE_ORDER`. The fitted ``ColumnTransformer`` selects by
#: position, so these must stay in sync with the list above.
ECOMMERCE_CATEGORICAL_INDICES = [0, 1, 2, 4, 8, 11]

#: Categorical column names, derived from the indices so the two cannot drift.
ECOMMERCE_CATEGORICAL_COLUMNS = [
    ECOMMERCE_FEATURE_ORDER[i] for i in ECOMMERCE_CATEGORICAL_INDICES
]

#: Number of quantile bins used to discretise signup-to-purchase latency.
TIME_TO_PURCHASE_BINS = 10

#: Probability above which a transaction is called fraudulent.
#:
#: Not the scikit-learn default of 0.5. This value was selected by maximising
#: F1 on a validation fold carved out of the training data — the test fold
#: played no part in choosing it — and it buys recall at the cost of some
#: precision, which is the right trade when a flagged order goes to a human
#: reviewer rather than straight to a refusal.
#:
#: ``backend/evaluation/fraud_eval.py`` re-derives the optimum on every run and
#: records whether it still agrees with this constant, so the served cut-off
#: cannot silently drift away from the evidence behind it.
FRAUD_DECISION_THRESHOLD = 0.2

#: Target column of the fraud dataset.
ECOMMERCE_TARGET = "class"


# ── Telecom churn ─────────────────────────────────────────────────────────────
#: Column order the churn ensemble is fitted on. ``backend/services.py`` imports
#: this list rather than restating it.
CHURN_FEATURE_ORDER = [
    "SeniorCitizen",
    "Dependents",
    "Contract_MonthToMonth",
    "Contract_One_year",
    "Contract_Two_year",
    "tenure_bin_New",
    "tenure_bin_Mid",
    "tenure_bin_Long",
    "InternetService_Fiber_optic",
    "OnlineSecurity",
    "TechSupport",
    "PaymentMethod_Electronic_check",
    "PaperlessBilling",
    "MonthlyCharges",
    "TotalCharges",
]

#: Target column of the churn dataset.
CHURN_TARGET = "Churn"

#: Probability above which a customer is flagged as likely to churn.
#:
#: Selected the same way as :data:`FRAUD_DECISION_THRESHOLD`: by maximising F1
#: on a validation fold carved out of training data. The churn model is
#: selected on PR-AUC, which is threshold-free, so the operating point has to
#: be set explicitly rather than inherited from ``predict()``'s implicit 0.5 —
#: particularly since the sweep found SMOTE lowers ranking quality and the
#: model is therefore trained on the untouched class balance.
CHURN_DECISION_THRESHOLD = 0.4
