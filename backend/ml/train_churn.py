"""
Telecom customer churn — training pipeline.

Cleaning is row-wise and deterministic, so it runs before the split. Everything
that is *fitted* — the label encoders, the one-hot encoder, and SMOTE — is
fitted on the training fold alone.

Public entry points:

``load_data``        read the Telco export
``clean_data``       row-wise cleaning and tenure binning (no fitted state)
``fit_encoders``     learn the categorical encodings from a training fold
``encode``           project any fold onto the production feature contract
``build_classifier`` the five-member voting ensemble
``train_churn_model``  end-to-end training that writes the served artifacts
"""
import os
import pickle
import warnings

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                              RandomForestClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from backend.features import CHURN_FEATURE_ORDER, CHURN_TARGET

warnings.filterwarnings("ignore")

#: Binary Yes/No style columns mapped to 0/1.
BINARY_COLUMNS = [
    "gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling",
    "Churn", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "MultipleLines", "SeniorCitizen",
]

#: Multi-level columns expanded by one-hot encoding.
ONE_HOT_COLUMNS = ["Contract", "PaymentMethod", "InternetService", "tenure_bin"]

#: Raw one-hot column names renamed to the API-safe identifiers.
COLUMN_RENAMES = {
    "Contract_Month-to-month": "Contract_MonthToMonth",
    "Contract_One year": "Contract_One_year",
    "Contract_Two year": "Contract_Two_year",
    "InternetService_Fiber optic": "InternetService_Fiber_optic",
    "PaymentMethod_Electronic check": "PaymentMethod_Electronic_check",
}

TENURE_BINS = [-1, 24, 48, 72]
TENURE_LABELS = ["New", "Mid", "Long"]


def load_data(filepath):
    """Read the Telco churn export."""
    return pd.read_csv(filepath)


def clean_data(df):
    """Row-wise cleaning: numeric coercion, service normalisation, tenure bins.

    Every operation is a fixed rule rather than a statistic learned from the
    data, so running this before the split introduces no leakage.
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    if "customerID" in df.columns:
        df = df.drop("customerID", axis=1)

    no_internet = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    present = [c for c in no_internet if c in df.columns]
    if present:
        df[present] = df[present].replace("No internet service", "No")
    if "MultipleLines" in df.columns:
        df["MultipleLines"] = df["MultipleLines"].replace("No phone service", "No")

    if "tenure" in df.columns:
        df["tenure_bin"] = pd.cut(
            df["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS, right=True
        )
    return df.reset_index(drop=True)


def fit_encoders(train_df):
    """Learn binary mappings and one-hot categories from a training fold."""
    binary_maps = {}
    for col in BINARY_COLUMNS:
        if col in train_df.columns:
            levels = sorted(str(v) for v in pd.Series(train_df[col]).dropna().unique())
            binary_maps[col] = {level: code for code, level in enumerate(levels)}

    one_hot_cols = [c for c in ONE_HOT_COLUMNS if c in train_df.columns]
    encoder = None
    if one_hot_cols:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoder.fit(train_df[one_hot_cols].astype(object))

    return {"binary_maps": binary_maps, "one_hot_columns": one_hot_cols, "encoder": encoder}


def encode(df, encoders):
    """Project a cleaned fold onto the production feature contract.

    The returned frame always carries :data:`CHURN_FEATURE_ORDER` in order,
    plus the target when it is present. Columns a fold never saw are filled
    with zeros so train and test frames stay aligned.
    """
    out = df.copy()

    for col, mapping in encoders["binary_maps"].items():
        if col in out.columns:
            out[col] = out[col].astype(str).map(mapping).fillna(0).astype("int64")

    one_hot_cols = encoders["one_hot_columns"]
    if one_hot_cols and encoders["encoder"] is not None:
        matrix = encoders["encoder"].transform(out[one_hot_cols].astype(object))
        names = encoders["encoder"].get_feature_names_out(one_hot_cols)
        expanded = pd.DataFrame(matrix, columns=names, index=out.index)
        out = pd.concat([out.drop(columns=one_hot_cols), expanded], axis=1)

    out = out.rename(columns=COLUMN_RENAMES)

    for column in CHURN_FEATURE_ORDER:
        if column not in out.columns:
            out[column] = 0.0

    columns = list(CHURN_FEATURE_ORDER)
    if CHURN_TARGET in out.columns:
        columns = columns + [CHURN_TARGET]
    return out[columns].reset_index(drop=True)


def preprocess_data(df):
    """Clean and encode in one step, fitting the encoders on the whole frame.

    Convenience wrapper for the dropdown metadata artifact. Do not use it to
    build an evaluation set.
    """
    cleaned = clean_data(df)
    return encode(cleaned, fit_encoders(cleaned))


def build_members(random_state=42):
    """The five candidate estimators, as ``(name, estimator)`` pairs."""
    return [
        ("gb", GradientBoostingClassifier(n_estimators=50, random_state=random_state)),
        ("ada", AdaBoostClassifier(n_estimators=50, random_state=random_state)),
        ("lr", LogisticRegression(max_iter=1000, random_state=random_state)),
        ("dt", DecisionTreeClassifier(max_depth=3, random_state=2)),
        ("rfc", RandomForestClassifier(n_estimators=50, max_depth=3, random_state=2)),
    ]


def build_classifier(voting="soft", random_state=42):
    """Assemble the five-member voting ensemble.

    ``voting="soft"`` averages member probabilities and therefore exposes
    ``predict_proba``; ``voting="hard"`` takes a majority vote and cannot
    report a confidence.
    """
    return VotingClassifier(estimators=build_members(random_state), voting=voting)


def build_model(kind="gradient_boosting", voting="soft", random_state=42):
    """Build the churn estimator named by ``kind``.

    ``"gradient_boosting"`` is a single gradient boosting classifier and is
    what the API serves: the offline evaluation found it scored at least as
    well as the full five-member ensemble on every threshold-free metric while
    answering roughly sixty times faster, because AdaBoost and the random
    forest dominate single-row inference cost without improving accuracy.
    ``"ensemble"`` builds the voting classifier, which the sweep still
    measures on every run.
    """
    if kind == "ensemble":
        return build_classifier(voting=voting, random_state=random_state)
    if kind == "gradient_boosting":
        return GradientBoostingClassifier(n_estimators=50, random_state=random_state)
    raise ValueError(f"Unknown churn model kind: {kind!r}")


def resample(x_train, y_train, random_state=42):
    """SMOTE-balance a training fold. Never call this on an evaluation fold.

    ``k_neighbors`` is bounded by the size of the *minority* class, not by the
    total row count: SMOTE interpolates between minority neighbours, so a fold
    with 500 rows but only 5 positives still only has 5 neighbours to draw
    from and raises ``Expected n_neighbors <= n_samples`` otherwise.
    """
    minority = pd.Series(y_train).value_counts().min()
    k_neighbors = max(1, min(5, int(minority) - 1))
    smote = SMOTE(random_state=random_state, k_neighbors=k_neighbors)
    return smote.fit_resample(x_train, y_train)


def train_churn_model(
    data_path,
    model_save_path,
    data_save_path,
    test_size=0.3,
    random_state=42,
    kind="gradient_boosting",
    voting="soft",
    use_smote=True,
):
    """Train the served churn ensemble and persist it with dropdown metadata."""
    df = load_data(data_path)
    cleaned = clean_data(df)

    if CHURN_TARGET not in cleaned.columns:
        raise ValueError("Churn column missing from data after preprocessing")
    if cleaned[CHURN_TARGET].nunique() < 2:
        raise ValueError("Need both classes to train.")

    train_raw, _ = train_test_split(
        cleaned,
        test_size=test_size,
        random_state=random_state,
        stratify=cleaned[CHURN_TARGET],
    )

    encoders = fit_encoders(train_raw)
    train = encode(train_raw, encoders)
    x_train = train[CHURN_FEATURE_ORDER]
    y_train = train[CHURN_TARGET]

    if use_smote:
        x_train, y_train = resample(x_train, y_train, random_state=random_state)

    classifier = build_model(kind=kind, voting=voting, random_state=random_state)
    classifier.fit(x_train, y_train)

    if model_save_path and data_save_path:
        os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
        os.makedirs(os.path.dirname(data_save_path), exist_ok=True)
        metadata = encode(cleaned, encoders)
        with open(data_save_path, "wb") as f:
            pickle.dump(metadata, f)
        with open(model_save_path, "wb") as f:
            pickle.dump(classifier, f)

    return classifier


if __name__ == "__main__":  # pragma: no cover
    from backend.config import DATA_DIR, MODELS_DIR

    train_churn_model(
        data_path=str(DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.xls"),
        model_save_path=str(MODELS_DIR / "churn" / "classifier.pkl"),
        data_save_path=str(MODELS_DIR / "churn" / "df.pkl"),
    )
