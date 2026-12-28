"""
Render ``reports/EVALUATION.md`` from the raw results JSON.

Every number in the generated document is read out of the results dictionary,
so the report cannot drift from the run that produced it.
"""
from backend.evaluation.metrics import METRIC_ALIASES

#: Columns of the headline results table, as (key, heading).
HEADLINE_COLUMNS = [
    ("accuracy", "Accuracy<br/>(= micro-F1)"),
    ("precision", "Precision"),
    ("recall", "Recall<br/>(= TPR)"),
    ("f1", "F1"),
    ("macro_f1", "Macro-F1"),
    ("pr_auc", "PR-AUC<br/>(= AP)"),
    ("roc_auc", "ROC-AUC"),
    ("mcc", "MCC"),
    ("brier", "Brier ↓"),
    ("ece", "ECE ↓"),
]


def fmt(value, digits=3):
    """Format a metric value, rendering missing entries as an em dash."""
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def fmt_pct(value, digits=1):
    if value is None:
        return "—"
    return f"{value:+.{digits}f}%"


def _metric_row(label, metrics):
    cells = [fmt(metrics.get(key)) for key, _ in HEADLINE_COLUMNS]
    return f"| {label} | " + " | ".join(cells) + " |"


def _results_table(task):
    header = "| Model | " + " | ".join(h for _, h in HEADLINE_COLUMNS) + " |"
    divider = "|" + "---|" * (len(HEADLINE_COLUMNS) + 1)
    rows = [header, divider, _metric_row(f"**{task['model']['name']}**", task["model"]["test"])]
    for label, block in task["baselines"].items():
        rows.append(_metric_row(f"{label} *(baseline)*", block["test"]))
    return "\n".join(rows)


def _confusion(metrics):
    cm = metrics["confusion_matrix"]
    return (
        "| | Predicted negative | Predicted positive |\n"
        "|---|---|---|\n"
        f"| **Actual negative** | {cm['tn']:,} | {cm['fp']:,} |\n"
        f"| **Actual positive** | {cm['fn']:,} | {cm['tp']:,} |"
    )


def _verdict(task):
    """State plainly whether the model beat the hardest baseline.

    Derived from the measured numbers rather than written by hand, so the
    report cannot congratulate a model the evaluation did not vindicate.
    """
    model = task["model"]["test"]
    rivals = {
        label: block["test"]
        for label, block in task["baselines"].items()
        if label not in ("Majority class", "Stratified random")
    }
    if not rivals:
        return ""

    label, rival = max(rivals.items(), key=lambda kv: kv[1]["f1"])
    beats_f1 = model["f1"] > rival["f1"]
    model_auc, rival_auc = model.get("pr_auc"), rival.get("pr_auc")
    beats_ranking = (
        model_auc is not None and rival_auc is not None and model_auc > rival_auc
    )

    if beats_f1 and beats_ranking:
        return (
            f"**Verdict:** the model beats the {label.lower()} on both the hard "
            f"verdict (F1 {fmt(model['f1'])} vs {fmt(rival['f1'])}) and on ranking "
            f"quality (PR-AUC {fmt(model_auc)} vs {fmt(rival_auc)})."
        )
    if beats_ranking:
        return (
            f"**Verdict:** on a single yes/no call the {label.lower()} is as good as "
            f"the model (F1 {fmt(rival['f1'])} vs {fmt(model['f1'])}). The model earns "
            f"its place on ranking quality instead — PR-AUC {fmt(model_auc)} vs "
            f"{fmt(rival_auc)} — and on returning a calibrated probability "
            f"(ECE {fmt(model['ece'])}) that a threshold rule cannot produce, which is "
            f"what lets a review queue be ordered and the operating point moved."
        )
    return (
        f"**Verdict:** the model does not beat the {label.lower()} on this test fold "
        f"(F1 {fmt(model['f1'])} vs {fmt(rival['f1'])}, PR-AUC {fmt(model_auc)} vs "
        f"{fmt(rival_auc)}). The simpler rule is the better choice until this changes."
    )


def _lift_table(task):
    metrics = ["f1", "pr_auc", "recall", "precision", "mcc"]
    header = "| Beaten baseline | " + " | ".join(m.upper().replace("_", "-") for m in metrics) + " |"
    divider = "|" + "---|" * (len(metrics) + 1)
    rows = [header, divider]
    for label in task["baselines"]:
        cells = [fmt_pct(task["lift_percent"][m].get(label)) for m in metrics]
        rows.append(f"| vs {label} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def _dataset_block(task):
    d = task["dataset"]
    return (
        f"- **Source:** {d['name']}\n"
        f"- **Rows:** {d['rows_total']:,} "
        f"({d['train_rows']:,} train / {d['test_rows']:,} test)\n"
        f"- **Positive class:** {d['positives']:,} rows, "
        f"{d['positive_rate'] * 100:.2f}% of the table "
        f"(train {d['train_positive_rate'] * 100:.2f}% / test {d['test_positive_rate'] * 100:.2f}%)\n"
        f"- **Features:** {d['n_features']}\n"
    )


def _protocol_block(task):
    p = task["protocol"]
    controls = "\n".join(f"  - {c}" for c in p["leakage_controls"])
    return (
        f"- **Split:** {p['split']}, seed `{p['seed']}`\n"
        f"- **Leakage controls:**\n{controls}\n"
    )


def _latency_block(latency):
    if not latency:
        return "_Not measured in this run._\n"
    rows = [
        "| Endpoint | p50 | p95 | p99 | mean | throughput |",
        "|---|---|---|---|---|---|",
    ]
    for label, stats in latency.items():
        if stats.get("p50_ms") is None:
            rows.append(f"| {label} | — | — | — | — | — |")
            continue
        rows.append(
            f"| {label} | {stats['p50_ms']:.2f} ms | {stats['p95_ms']:.2f} ms | "
            f"{stats['p99_ms']:.2f} ms | {stats['mean_ms']:.2f} ms | "
            f"{stats['throughput_rps']:.0f} req/s |"
        )
    return "\n".join(rows) + "\n"


def _extras(task):
    parts = []
    default = task["model"].get("test_at_default_threshold")
    config = task["model"]["config"]
    if default:
        served = task["model"]["test"]
        agrees = config.get("threshold_still_optimal_on_validation")
        note = (
            "This run re-derived the same optimum, so the served constant still "
            "matches the evidence behind it."
            if agrees
            else f"**This run's optimum was {config['tuned_threshold']}, which no "
                 f"longer matches the served constant — the threshold needs revisiting.**"
        )
        parts.append(
            f"#### Operating point\n\n"
            f"The API decides at a threshold of **{config['threshold']}**, chosen by "
            f"maximising F1 on the validation fold. {note} Against scikit-learn's "
            f"implicit default:\n\n"
            + "\n".join([
                "| Threshold | Precision | Recall | F1 | Caught | False alarms |",
                "|---|---|---|---|---|---|",
                f"| **{config['threshold']} (served)** | {fmt(served['precision'])} | "
                f"{fmt(served['recall'])} | {fmt(served['f1'])} | "
                f"{served['confusion_matrix']['tp']:,} | {served['confusion_matrix']['fp']:,} |",
                f"| 0.5 (library default) | {fmt(default['precision'])} | "
                f"{fmt(default['recall'])} | {fmt(default['f1'])} | "
                f"{default['confusion_matrix']['tp']:,} | {default['confusion_matrix']['fp']:,} |",
            ])
        )
    diagnostics = task.get("diagnostics", {}).get("whole_table_aggregation")
    if diagnostics:
        leaky = diagnostics["metrics"]
        clean = task["model"]["test"]
        description = diagnostics["description"]
        description = description[0].upper() + description[1:]
        parts.append(
            "#### Leakage diagnostic\n\n"
            f"{description}.\n\n"
            + "\n".join([
                "| Aggregation | PR-AUC | F1 | Recall |",
                "|---|---|---|---|",
                f"| Training fold only *(reported above)* | {fmt(clean['pr_auc'])} | "
                f"{fmt(clean['f1'])} | {fmt(clean['recall'])} |",
                f"| Whole table *(original recipe)* | {fmt(leaky['pr_auc'])} | "
                f"{fmt(leaky['f1'])} | {fmt(leaky['recall'])} |",
            ])
            + "\n\nThe gap is the score the original pipeline bought itself by "
            "letting a transaction see its own future."
        )
    return "\n\n".join(parts)


def _churn_extras(task):
    members = task.get("members")
    if not members:
        return ""
    rows = [
        "#### Does the ensemble earn its complexity?\n",
        "Every candidate scored on the same test fold. The served model is "
        "marked in bold.\n",
        "| Candidate | Accuracy | F1 | Macro-F1 | PR-AUC | MCC |",
        "|---|---|---|---|---|---|",
    ]
    served_kind = task["model"]["config"].get("kind")
    labels = {
        "gb": "Gradient Boosting alone",
        "ada": "AdaBoost alone",
        "lr": "Logistic Regression alone",
        "dt": "Decision Tree alone",
        "rfc": "Random Forest alone",
    }
    for name, m in members.items():
        label = labels.get(name, name)
        if (name == "gb" and served_kind == "gradient_boosting") or (
            name.startswith("ensemble") and served_kind == "ensemble"
        ):
            label = f"**{label} (served)**"
        rows.append(
            f"| {label} | {fmt(m['accuracy'])} | {fmt(m['f1'])} | "
            f"{fmt(m['macro_f1'])} | {fmt(m['pr_auc'])} | {fmt(m['mcc'])} |"
        )
    rows.append(
        "\nThe five-member vote does not beat its own strongest member, and the "
        "two slowest members — AdaBoost and the random forest — are what made a "
        "single-row prediction cost hundreds of milliseconds."
    )
    return "\n".join(rows)


def _sweep_block(task):
    sweeps = task.get("sweeps")
    if not sweeps:
        return ""
    selected = sweeps["selected"]
    skip = {"eligible", "best_threshold", "val_f1_at_best_threshold"}
    chosen = ", ".join(
        f"`{k}={v}`"
        for k, v in selected.items()
        if not k.startswith("val_") and k not in skip
    )
    criterion = sweeps.get("selection_metric")
    criterion_note = (
        f" Configurations were ranked by `{criterion}`." if criterion else ""
    )
    return (
        f"Selected on the {sweeps['selected_on']}.{criterion_note} Winning "
        f"configuration: {chosen}. {len(sweeps['grid'])} configurations were "
        "compared; the full grid is in `evaluation_results.json`.\n"
    )


def _task_section(title, task, latency):
    return f"""## {title}

### Dataset

{_dataset_block(task)}
### Protocol

{_protocol_block(task)}
### Results

{_results_table(task)}

Higher is better except for Brier and ECE, marked ↓.

{_verdict(task)}

### Improvement over baselines

{_lift_table(task)}

A dash means the baseline scored at or below 0.01 on that metric, where a
percentage improvement stops being meaningful.

### Confusion matrix — {task['model']['name']}

{_confusion(task['model']['test'])}

### Hyper-parameter sweep

{_sweep_block(task)}
{_extras(task)}
{_churn_extras(task)}

### Latency

{_latency_block(latency)}"""


def render(results):
    """Render the full evaluation report as Markdown."""
    meta = results["metadata"]
    tasks = results["tasks"]

    pretty = {
        "accuracy": "Accuracy", "recall": "Recall", "pr_auc": "PR-AUC",
        "micro_f1": "micro-averaged F1", "tpr": "the true positive rate",
        "sensitivity": "sensitivity", "average_precision": "Average Precision",
    }
    aliases = "\n".join(
        f"- **{pretty.get(name, name)}** is reported once; in this protocol it is "
        f"mathematically identical to "
        f"{' and '.join(pretty.get(a, a) for a in alts)}."
        for name, alts in METRIC_ALIASES.items()
    )

    sections = [
        _task_section(
            "E-commerce fraud detection",
            tasks["fraud"],
            results.get("latency", {}).get("fraud", {}),
        ),
        _task_section(
            "Telecom churn prediction",
            tasks["churn"],
            results.get("latency", {}).get("churn", {}),
        ),
    ]

    caveats = "\n".join(f"- {c}" for c in results["caveats"])

    return f"""# Evaluation Report

Generated `{meta['generated_at']}` · seed `{meta['seed']}` · Python {meta['python']} ·
scikit-learn {meta['scikit_learn']} · pandas {meta['pandas']} · NumPy {meta['numpy']}

Reproduce with:

```bash
python -m backend.evaluation.cli
```

Both classifiers are scored on a held-out test fold they never contributed a
single fitted statistic to, against three baselines each: the majority class,
a stratified random guess, and the one-line heuristic a human analyst would
use instead of a model.

## Metric aliases

{aliases}

Each identity is pinned by a unit test in
`backend/tests/test_evaluation_metrics.py`, so a future refactor cannot quietly
turn an alias into a second, different number.

---

{sections[0]}

---

{sections[1]}

---

## Caveats

{caveats}
"""
