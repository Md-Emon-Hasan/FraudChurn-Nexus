"""
E-commerce fraud detection — training pipeline.

The pipeline is split into a row-wise stage and an aggregate stage so that every
statistic learned from the data (device frequencies, per-IP spend totals,
latency quantile edges) can be fitted on the training fold alone and merely
*applied* to the evaluation fold. Fitting those aggregates over the full table —
as the original notebook did — lets a transaction's own future reuse of a device
leak backwards into its feature vector, which inflates offline scores.

Public entry points:

``prepare_dataset``     raw CSVs -> row-wise features (no fitted statistics)
``split_dataset``       stratified train/test split on the row-wise frame
``fit_aggregates``      learn device/IP/latency statistics from a training fold
``apply_aggregates``    project any fold onto the production feature contract
``build_pipeline``      the one-hot + logistic regression estimator
``train_ecommerce_model``  end-to-end training that writes the served artifacts
"""
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   StandardScaler)

from backend.features import (ECOMMERCE_CATEGORICAL_INDICES,
                              ECOMMERCE_FEATURE_ORDER, ECOMMERCE_TARGET,
                              TIME_TO_PURCHASE_BINS)

UNKNOWN_COUNTRY = "Unknown Country"

#: Columns needed to fit the aggregates but never fed to the model.
_AGGREGATION_KEYS = ["device_id", "ip_address", "purchase_value"]


def load_data(fraud_path, ip_path):
    """Read the raw transaction table and the IP-to-country range table."""
    fraud_data = pd.read_csv(fraud_path)
    ip_data = pd.read_csv(ip_path)
    return fraud_data, ip_data


def transform_ip(arg, ip_data):
    """Resolve a single integer IP to a country name.

    Kept for callers that need a scalar lookup; :func:`map_ip_to_country` is the
    vectorised equivalent used by the pipeline and is many orders of magnitude
    faster on a full table.
    """
    try:
        match = ip_data[
            (ip_data.lower_bound_ip_address < arg)
            & (ip_data.upper_bound_ip_address > arg)
        ]
        if not match.empty:
            return match.iloc[0].country
        return UNKNOWN_COUNTRY
    except Exception:
        return UNKNOWN_COUNTRY


def map_ip_to_country(ip_values, ip_data):
    """Vectorised IP-range lookup.

    Returns the country whose half-open range contains each IP, or
    ``"Unknown Country"``. The ranges are a static reference table, so this
    lookup carries no information about the target and is safe to apply before
    the train/test split.
    """
    ranges = ip_data.sort_values("lower_bound_ip_address")
    lower = ranges["lower_bound_ip_address"].to_numpy()
    upper = ranges["upper_bound_ip_address"].to_numpy()
    country = ranges["country"].to_numpy()

    values = np.asarray(ip_values, dtype="float64")
    if len(lower) == 0:
        return np.full(len(values), UNKNOWN_COUNTRY, dtype=object)

    idx = np.searchsorted(lower, values, side="right") - 1
    safe = np.clip(idx, 0, len(lower) - 1)
    inside = (idx >= 0) & (values > lower[safe]) & (values < upper[safe])
    return np.where(inside, country[safe].astype(object), UNKNOWN_COUNTRY)


def prepare_dataset(fraud_data, ip_data):
    """Build every row-wise feature, keeping the keys the aggregates need.

    Nothing here is fitted from the data, so it is safe to run before splitting.
    Rows whose timestamps cannot be parsed are dropped, matching the behaviour
    the served model was trained with.
    """
    data = fraud_data.copy()
    data["country_name"] = map_ip_to_country(data["ip_address"], ip_data)

    signup = pd.to_datetime(data["signup_time"], errors="coerce")
    purchase = pd.to_datetime(data["purchase_time"], errors="coerce")

    data["signup_month"] = signup.dt.month
    data["signup_day"] = signup.dt.day
    data["signup_day_name"] = signup.dt.day_name()
    data["purchase_month"] = purchase.dt.month
    data["purchase_day"] = purchase.dt.day
    data["purchase_day_name"] = purchase.dt.day_name()
    data["time_to_purchase_seconds"] = (purchase - signup).dt.total_seconds()

    data = data.drop(columns=["signup_time", "purchase_time", "user_id"], errors="ignore")
    if "sex" in data.columns:
        data["sex"] = data["sex"].astype(object)

    data = data.replace([np.inf, -np.inf], np.nan)
    keep = [
        c
        for c in data.columns
        if c in ECOMMERCE_FEATURE_ORDER + _AGGREGATION_KEYS + [ECOMMERCE_TARGET, "time_to_purchase_seconds"]
    ]
    return data[keep].dropna().reset_index(drop=True)


def split_dataset(data, test_size=0.20, random_state=59):
    """Stratified train/test split of the row-wise frame."""
    stratify = data[ECOMMERCE_TARGET] if data[ECOMMERCE_TARGET].nunique() > 1 else None
    return train_test_split(
        data, test_size=test_size, random_state=random_state, stratify=stratify
    )


def fit_aggregates(train_data):
    """Learn device counts, per-IP spend and latency bin edges from one fold."""
    latency = train_data["time_to_purchase_seconds"].to_numpy(dtype="float64")
    quantiles = np.linspace(0, 1, TIME_TO_PURCHASE_BINS + 1)[1:-1]
    edges = np.unique(np.quantile(latency, quantiles)) if len(latency) else np.array([])

    return {
        "device_counts": train_data["device_id"].value_counts().to_dict(),
        "ip_amount_totals": train_data.groupby("ip_address")["purchase_value"].sum().to_dict(),
        "time_bin_edges": edges,
    }


def apply_aggregates(data, aggregates):
    """Project a fold onto the 13-column production feature contract.

    Entities absent from the training fold fall back to the value a
    first-ever sighting would produce: a device count of 1, and an IP spend
    total equal to the row's own purchase value.
    """
    out = data.copy()
    counts = aggregates["device_counts"]
    totals = aggregates["ip_amount_totals"]
    edges = aggregates["time_bin_edges"]

    out["n_device_occur"] = out["device_id"].map(lambda d: counts.get(d, 1)).astype("int64")
    out["amount_purchase_per_ip"] = [
        totals.get(ip, value)
        for ip, value in zip(out["ip_address"], out["purchase_value"])
    ]

    latency = out["time_to_purchase_seconds"].to_numpy(dtype="float64")
    bin_index = np.searchsorted(edges, latency, side="right") if len(edges) else np.zeros(len(out), dtype=int)
    # The denominator is offset by one: the lowest latency bin is index 0, and
    # dividing by it produced the infinities the original pipeline had to drop
    # rows for. Offsetting keeps every transaction scoreable.
    out["purchase_over_time"] = 1000.0 * out["amount_purchase_per_ip"] / (bin_index + 1)

    columns = list(ECOMMERCE_FEATURE_ORDER)
    if ECOMMERCE_TARGET in out.columns:
        columns = columns + [ECOMMERCE_TARGET]
    return out[columns].reset_index(drop=True)


def preprocess_data(fraud_data, ip_data):
    """Row-wise features plus aggregates fitted on the whole table.

    Convenience wrapper for callers that want a single feature frame and are not
    measuring generalisation — the dropdown metadata artifact, for instance. Do
    not use it to build an evaluation set: the aggregates it fits have seen
    every row.
    """
    prepared = prepare_dataset(fraud_data, ip_data)
    return apply_aggregates(prepared, fit_aggregates(prepared))


#: Positional indices of the numeric columns, i.e. everything not categorical.
NUMERIC_INDICES = [
    i for i in range(len(ECOMMERCE_FEATURE_ORDER))
    if i not in ECOMMERCE_CATEGORICAL_INDICES
]


def build_numeric_transformer(kind):
    """Preprocessing applied to the numeric columns before the linear model.

    This matters more than it looks. The numeric features span wildly
    different ranges — ``n_device_occur`` runs 1 to 18 while
    ``purchase_over_time`` reaches 1.2 million — and an L2 penalty is applied
    uniformly to every coefficient. Passing them through unscaled lets the
    penalty flatten the coefficient on the single most predictive feature
    (``n_device_occur`` correlates 0.66 with fraud yet was fitted at -0.002,
    the wrong sign), while ``age`` dominated the model for no good reason.

    ``"log_standard"`` additionally compresses the heavy right tail of the
    spend-velocity feature before standardising.
    """
    if kind == "passthrough":
        return "passthrough"
    if kind == "standard":
        return StandardScaler()
    if kind == "log_standard":
        return Pipeline([
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ])
    raise ValueError(f"Unknown numeric transform: {kind!r}")


def build_pipeline(C=1.0, class_weight=None, max_iter=1000, random_state=59,
                   numeric_transform="log_standard"):
    """One-hot the categorical columns, scale the numeric ones, then fit."""
    step1 = ColumnTransformer(
        transformers=[
            (
                "col_tnf",
                OneHotEncoder(sparse_output=False, drop="first", handle_unknown="ignore"),
                ECOMMERCE_CATEGORICAL_INDICES,
            ),
            ("num", build_numeric_transformer(numeric_transform), NUMERIC_INDICES),
        ],
    )
    step2 = LogisticRegression(
        C=C, class_weight=class_weight, max_iter=max_iter, random_state=random_state
    )
    return Pipeline([("step1", step1), ("step2", step2)])


def train_ecommerce_model(
    fraud_data_path,
    ip_data_path,
    model_save_path,
    data_save_path,
    test_size=0.20,
    random_state=59,
    C=1.0,
    class_weight=None,
    numeric_transform="log_standard",
):
    """Train the served fraud model and persist it with its dropdown metadata.

    The aggregates are fitted on the training fold only, so the artifact written
    here is the same model the evaluation harness scores.
    """
    fraud_data, ip_data = load_data(fraud_data_path, ip_data_path)
    prepared = prepare_dataset(fraud_data, ip_data)

    train_raw, _ = split_dataset(prepared, test_size=test_size, random_state=random_state)
    aggregates = fit_aggregates(train_raw)

    train = apply_aggregates(train_raw, aggregates)
    x_train = train[ECOMMERCE_FEATURE_ORDER]
    y_train = train[ECOMMERCE_TARGET]

    pipe = build_pipeline(
        C=C, class_weight=class_weight, random_state=random_state,
        numeric_transform=numeric_transform,
    )
    pipe.fit(x_train, y_train)

    if model_save_path and data_save_path:
        os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
        os.makedirs(os.path.dirname(data_save_path), exist_ok=True)
        # Dropdown metadata needs every category the UI may offer, so it is
        # built from the full table rather than the training fold.
        metadata = apply_aggregates(prepared, aggregates)
        with open(data_save_path, "wb") as f:
            pickle.dump(metadata, f)
        with open(model_save_path, "wb") as f:
            pickle.dump(pipe, f)

    return pipe


if __name__ == "__main__":  # pragma: no cover
    from backend.config import DATA_DIR, MODELS_DIR

    train_ecommerce_model(
        fraud_data_path=str(DATA_DIR / "Fraud_Data.csv"),
        ip_data_path=str(DATA_DIR / "IpAddress_to_Country.csv"),
        model_save_path=str(MODELS_DIR / "ecommerce" / "model.pkl"),
        data_save_path=str(MODELS_DIR / "ecommerce" / "raw_data.pkl"),
    )
