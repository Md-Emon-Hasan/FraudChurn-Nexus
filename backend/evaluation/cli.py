"""
One-command offline evaluation.

    python -m backend.evaluation.cli

Runs both classifiers end to end against their baselines, measures serving
latency through the real service layer, and writes
``reports/evaluation_results.json`` and ``reports/EVALUATION.md``.

By default the models that were scored are also written back as the served
artifacts, so the published numbers describe the model the API actually loads.
Pass ``--no-export`` to leave ``backend/models/`` untouched.
"""
import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from backend.config import BASE_DIR, DATA_DIR, MODELS_DIR
from backend.evaluation import churn_eval, fraud_eval, report
from backend.evaluation.latency import measure

CAVEATS = [
    "Both datasets are public benchmarks, not this deployment's own traffic; "
    "absolute numbers will move on real production data.",
    "The fraud model's device and IP aggregates are fitted on the training fold, "
    "so a test transaction whose device never appeared in training is scored as "
    "a first sighting. That is the honest offline analogue of scoring a genuinely "
    "new device, and it is strictly harder than the original whole-table recipe.",
    "Latency is measured in-process through backend.services on one machine, "
    "including the SQLite write but excluding the HTTP hop and any network time.",
    "There is no temporal split: both datasets are scored by random stratified "
    "sampling, so the numbers do not capture drift over time.",
    "Single train/test split rather than cross-validation; the test folds hold "
    "30,223 (fraud) and 2,113 (churn) rows, large enough that the headline "
    "metrics are stable, but no confidence intervals are reported.",
]


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(BASE_DIR),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return None


def _native(value):
    """Unwrap NumPy scalars so Pydantic sees plain Python types."""
    return value.item() if hasattr(value, "item") else value


def _latency_payloads(n=64):
    """Realistic request payloads drawn from the persisted metadata frames."""
    from backend import model_loader
    from backend.features import CHURN_FEATURE_ORDER, ECOMMERCE_FEATURE_ORDER
    from backend.schemas import EcommerceFraudRequest, TelecomChurnRequest

    def build(frame, columns, schema):
        if frame is None:
            return []
        sample = frame.sample(n=min(n, len(frame)), random_state=0)
        return [
            schema(**{c: _native(row[c]) for c in columns})
            for _, row in sample.iterrows()
        ]

    return (
        build(model_loader.ecommerce_raw_data, ECOMMERCE_FEATURE_ORDER, EcommerceFraudRequest),
        build(model_loader.churn_df, CHURN_FEATURE_ORDER, TelecomChurnRequest),
    )


def measure_latency(n_requests, warmup):
    """Time both endpoints through the production service layer.

    The SQLite write stays enabled because a real request pays for it, but it
    is redirected to a throwaway database so a benchmark never appends
    thousands of synthetic rows to the real prediction log.
    """
    import tempfile

    from backend import database, services

    fraud_payloads, churn_payloads = _latency_payloads()

    original_db = database.DB_PATH
    with tempfile.TemporaryDirectory() as tmp:
        database.DB_PATH = str(Path(tmp) / "latency.db")
        try:
            database.init_db()
            return {
                "fraud": {
                    "POST /api/ecommerce/predict": measure(
                        services.predict_ecommerce_fraud, fraud_payloads, n_requests, warmup
                    )
                },
                "churn": {
                    "POST /api/churn/predict": measure(
                        services.predict_telecom_churn, churn_payloads, n_requests, warmup
                    )
                },
            }
        finally:
            database.DB_PATH = original_db


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m backend.evaluation.cli",
        description="Offline evaluation for the FraudChurn Nexus classifiers.",
    )
    parser.add_argument("--seed", type=int, default=59,
                        help="seed for the fraud split and all sweeps (default: 59)")
    parser.add_argument("--churn-seed", type=int, default=42,
                        help="seed for the churn split (default: 42)")
    parser.add_argument("--output-dir", default=str(BASE_DIR / "reports"),
                        help="where to write the JSON and Markdown reports")
    parser.add_argument("--latency-requests", type=int, default=500,
                        help="timed calls per endpoint (default: 500)")
    parser.add_argument("--latency-warmup", type=int, default=50,
                        help="discarded warm-up calls per endpoint (default: 50)")
    parser.add_argument("--no-export", action="store_true",
                        help="do not write the scored models back to backend/models/")
    parser.add_argument("--no-diagnostics", action="store_true",
                        help="skip the whole-table leakage diagnostic (one extra fit)")
    parser.add_argument("--skip-latency", action="store_true",
                        help="skip latency measurement")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    export = not args.no_export
    fraud_model_path = MODELS_DIR / "ecommerce" / "model.pkl"
    fraud_meta_path = MODELS_DIR / "ecommerce" / "raw_data.pkl"
    churn_model_path = MODELS_DIR / "churn" / "classifier.pkl"
    churn_meta_path = MODELS_DIR / "churn" / "df.pkl"

    print("[1/4] Evaluating e-commerce fraud classifier ...", flush=True)
    fraud = fraud_eval.evaluate(
        fraud_path=str(DATA_DIR / "Fraud_Data.csv"),
        ip_path=str(DATA_DIR / "IpAddress_to_Country.csv"),
        seed=args.seed,
        run_diagnostics=not args.no_diagnostics,
        export_model_path=str(fraud_model_path) if export else None,
        export_metadata_path=str(fraud_meta_path) if export else None,
    )

    print("[2/4] Evaluating telecom churn ensemble ...", flush=True)
    churn = churn_eval.evaluate(
        data_path=str(DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.xls"),
        seed=args.churn_seed,
        export_model_path=str(churn_model_path) if export else None,
        export_metadata_path=str(churn_meta_path) if export else None,
    )

    latency = {}
    if not args.skip_latency:
        print("[3/4] Measuring serving latency ...", flush=True)
        latency = measure_latency(args.latency_requests, args.latency_warmup)
    else:
        print("[3/4] Skipping latency measurement.", flush=True)

    results = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "seed": args.seed,
            "churn_seed": args.churn_seed,
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "git_commit": _git_commit(),
            "artifacts_exported": export,
        },
        "tasks": {"fraud": fraud, "churn": churn},
        "latency": latency,
        "caveats": CAVEATS,
    }

    print("[4/4] Writing reports ...", flush=True)
    json_path = output_dir / "evaluation_results.json"
    md_path = output_dir / "EVALUATION.md"
    json_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    md_path.write_text(report.render(results), encoding="utf-8")

    print(f"\nWrote {json_path}")
    print(f"Wrote {md_path}")
    if export:
        print(f"Exported scored artifacts to {MODELS_DIR}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
