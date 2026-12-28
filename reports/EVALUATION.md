# Evaluation Report

Generated `2026-12-28 11:44:24 UTC` · seed `59` · Python 3.11.9 ·
scikit-learn 1.2.2 · pandas 2.0.3 · NumPy 1.24.3

Reproduce with:

```bash
python -m backend.evaluation.cli
```

Both classifiers are scored on a held-out test fold they never contributed a
single fitted statistic to, against three baselines each: the majority class,
a stratified random guess, and the one-line heuristic a human analyst would
use instead of a model.

## Metric aliases

- **Accuracy** is reported once; in this protocol it is mathematically identical to micro-averaged F1.
- **Recall** is reported once; in this protocol it is mathematically identical to the true positive rate and sensitivity.
- **PR-AUC** is reported once; in this protocol it is mathematically identical to Average Precision.

Each identity is pinned by a unit test in
`backend/tests/test_evaluation_metrics.py`, so a future refactor cannot quietly
turn an alias into a second, different number.

---

## E-commerce fraud detection

### Dataset

- **Source:** E-commerce transactions (Fraud_Data.csv + IpAddress_to_Country.csv)
- **Rows:** 151,112 (120,889 train / 30,223 test)
- **Positive class:** 14,151 rows, 9.36% of the table (train 9.36% / test 9.36%)
- **Features:** 13

### Protocol

- **Split:** stratified 80/20 train/test, seed `59`
- **Leakage controls:**
  - device counts, per-IP spend totals and latency bin edges fitted on the training fold only
  - unseen devices fall back to a count of 1; unseen IPs to the row's own purchase value
  - hyper-parameters and decision threshold selected on a validation carve-out of train

### Results

| Model | Accuracy<br/>(= micro-F1) | Precision | Recall<br/>(= TPR) | F1 | Macro-F1 | PR-AUC<br/>(= AP) | ROC-AUC | MCC | Brier ↓ | ECE ↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| **One-hot + Logistic Regression** | 0.952 | 0.903 | 0.545 | 0.679 | 0.827 | 0.610 | 0.772 | 0.680 | 0.045 | 0.008 |
| Majority class *(baseline)* | 0.906 | 0.000 | 0.000 | 0.000 | 0.475 | 0.094 | 0.500 | 0.000 | 0.094 | 0.094 |
| Stratified random *(baseline)* | 0.829 | 0.082 | 0.081 | 0.082 | 0.494 | 0.093 | 0.494 | -0.013 | 0.171 | 0.171 |
| Repeat-device rule *(baseline)* | 0.951 | 0.889 | 0.547 | 0.678 | 0.826 | 0.529 | 0.770 | 0.675 | 0.049 | 0.049 |

Higher is better except for Brier and ECE, marked ↓.

**Verdict:** the model beats the repeat-device rule on both the hard verdict (F1 0.679 vs 0.678) and on ranking quality (PR-AUC 0.610 vs 0.529).

### Improvement over baselines

| Beaten baseline | F1 | PR-AUC | RECALL | PRECISION | MCC |
|---|---|---|---|---|---|
| vs Majority class | — | +551.5% | — | — | — |
| vs Stratified random | +733.3% | +558.0% | +572.9% | +999.3% | — |
| vs Repeat-device rule | +0.3% | +15.3% | -0.5% | +1.6% | +0.6% |

A dash means the baseline scored at or below 0.01 on that metric, where a
percentage improvement stops being meaningful.

### Confusion matrix — One-hot + Logistic Regression

| | Predicted negative | Predicted positive |
|---|---|---|
| **Actual negative** | 27,228 | 165 |
| **Actual positive** | 1,289 | 1,541 |

### Hyper-parameter sweep

Selected on the validation fold (20% of train), test fold untouched. Configurations were ranked by `val_f1_at_best_threshold`. Winning configuration: `numeric_transform=log_standard`, `C=0.1`, `class_weight=None`. 12 configurations were compared; the full grid is in `evaluation_results.json`.

#### Operating point

The API decides at a threshold of **0.2**, chosen by maximising F1 on the validation fold. This run re-derived the same optimum, so the served constant still matches the evidence behind it. Against scikit-learn's implicit default:

| Threshold | Precision | Recall | F1 | Caught | False alarms |
|---|---|---|---|---|---|
| **0.2 (served)** | 0.903 | 0.545 | 0.679 | 1,541 | 165 |
| 0.5 (library default) | 0.910 | 0.539 | 0.677 | 1,524 | 151 |

#### Leakage diagnostic

Aggregates fitted on the full table (original recipe) — a transaction's own future device reuse leaks backwards.

| Aggregation | PR-AUC | F1 | Recall |
|---|---|---|---|
| Training fold only *(reported above)* | 0.610 | 0.679 | 0.545 |
| Whole table *(original recipe)* | 0.685 | 0.675 | 0.553 |

The gap is the score the original pipeline bought itself by letting a transaction see its own future.


### Latency

| Endpoint | p50 | p95 | p99 | mean | throughput |
|---|---|---|---|---|---|
| POST /api/ecommerce/predict | 14.14 ms | 19.60 ms | 22.17 ms | 14.73 ms | 68 req/s |


---

## Telecom churn prediction

### Dataset

- **Source:** Telco customer churn (WA_Fn-UseC_-Telco-Customer-Churn.xls)
- **Rows:** 7,043 (4,930 train / 2,113 test)
- **Positive class:** 1,869 rows, 26.54% of the table (train 26.53% / test 26.55%)
- **Features:** 15

### Protocol

- **Split:** stratified 70/30 train/test, seed `42`
- **Leakage controls:**
  - label and one-hot encoders fitted on the training fold only
  - SMOTE applied to the training fold only, after the split
  - voting mode, SMOTE and threshold selected on a validation carve-out of train

### Results

| Model | Accuracy<br/>(= micro-F1) | Precision | Recall<br/>(= TPR) | F1 | Macro-F1 | PR-AUC<br/>(= AP) | ROC-AUC | MCC | Brier ↓ | ECE ↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| **Gradient Boosting (50 estimators)** | 0.790 | 0.596 | 0.645 | 0.620 | 0.737 | 0.662 | 0.845 | 0.476 | 0.135 | 0.013 |
| Majority class *(baseline)* | 0.735 | 0.000 | 0.000 | 0.000 | 0.423 | 0.265 | 0.500 | 0.000 | 0.265 | 0.265 |
| Stratified random *(baseline)* | 0.602 | 0.250 | 0.250 | 0.250 | 0.489 | 0.262 | 0.489 | -0.022 | 0.398 | 0.398 |
| Month-to-month rule *(baseline)* | 0.650 | 0.424 | 0.884 | 0.573 | 0.638 | 0.405 | 0.725 | 0.399 | 0.350 | 0.350 |

Higher is better except for Brier and ECE, marked ↓.

**Verdict:** the model beats the month-to-month rule on both the hard verdict (F1 0.620 vs 0.573) and on ranking quality (PR-AUC 0.662 vs 0.405).

### Improvement over baselines

| Beaten baseline | F1 | PR-AUC | RECALL | PRECISION | MCC |
|---|---|---|---|---|---|
| vs Majority class | — | +149.3% | — | — | — |
| vs Stratified random | +148.4% | +153.1% | +158.6% | +139.0% | — |
| vs Month-to-month rule | +8.2% | +63.3% | -27.0% | +40.8% | +19.2% |

A dash means the baseline scored at or below 0.01 on that metric, where a
percentage improvement stops being meaningful.

### Confusion matrix — Gradient Boosting (50 estimators)

| | Predicted negative | Predicted positive |
|---|---|---|
| **Actual negative** | 1,307 | 245 |
| **Actual positive** | 199 | 362 |

### Hyper-parameter sweep

Selected on the validation fold (20% of train), test fold untouched. Configurations were ranked by `val_f1_at_best_threshold`. Winning configuration: `kind=gradient_boosting`, `voting=None`, `smote=False`. 6 configurations were compared; the full grid is in `evaluation_results.json`.

#### Operating point

The API decides at a threshold of **0.4**, chosen by maximising F1 on the validation fold. This run re-derived the same optimum, so the served constant still matches the evidence behind it. Against scikit-learn's implicit default:

| Threshold | Precision | Recall | F1 | Caught | False alarms |
|---|---|---|---|---|---|
| **0.4 (served)** | 0.596 | 0.645 | 0.620 | 362 | 245 |
| 0.5 (library default) | 0.653 | 0.494 | 0.562 | 277 | 147 |
#### Does the ensemble earn its complexity?

Every candidate scored on the same test fold. The served model is marked in bold.

| Candidate | Accuracy | F1 | Macro-F1 | PR-AUC | MCC |
|---|---|---|---|---|---|
| **Gradient Boosting alone (served)** | 0.796 | 0.562 | 0.715 | 0.662 | 0.440 |
| AdaBoost alone | 0.790 | 0.567 | 0.714 | 0.651 | 0.434 |
| Logistic Regression alone | 0.794 | 0.567 | 0.716 | 0.625 | 0.440 |
| Decision Tree alone | 0.784 | 0.458 | 0.662 | 0.553 | 0.374 |
| Random Forest alone | 0.785 | 0.478 | 0.671 | 0.621 | 0.382 |
| ensemble (all five, soft) | 0.793 | 0.524 | 0.696 | 0.647 | 0.416 |

The five-member vote does not beat its own strongest member, and the two slowest members — AdaBoost and the random forest — are what made a single-row prediction cost hundreds of milliseconds.

### Latency

| Endpoint | p50 | p95 | p99 | mean | throughput |
|---|---|---|---|---|---|
| POST /api/churn/predict | 5.76 ms | 7.78 ms | 9.40 ms | 6.02 ms | 166 req/s |


---

## Caveats

- Both datasets are public benchmarks, not this deployment's own traffic; absolute numbers will move on real production data.
- The fraud model's device and IP aggregates are fitted on the training fold, so a test transaction whose device never appeared in training is scored as a first sighting. That is the honest offline analogue of scoring a genuinely new device, and it is strictly harder than the original whole-table recipe.
- Latency is measured in-process through backend.services on one machine, including the SQLite write but excluding the HTTP hop and any network time.
- There is no temporal split: both datasets are scored by random stratified sampling, so the numbers do not capture drift over time.
- Single train/test split rather than cross-validation; the test folds hold 30,223 (fraud) and 2,113 (churn) rows, large enough that the headline metrics are stable, but no confidence intervals are reported.
