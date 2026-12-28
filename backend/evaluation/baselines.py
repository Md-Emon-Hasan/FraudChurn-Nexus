"""
Trivial baselines every model in this project has to beat.

Three floors, in increasing order of difficulty:

* **Majority class** — always answer "not fraud" / "will not churn". On an
  imbalanced dataset this alone scores a high accuracy, which is precisely why
  accuracy is reported next to it rather than on its own.
* **Stratified random** — guess at the training base rate. The chance floor.
* **Domain rule** — the one-line heuristic a human analyst would apply without
  any model at all. This is the baseline the project actually has to earn its
  keep against.
"""
import numpy as np
from sklearn.dummy import DummyClassifier


class RuleBaseline:
    """Threshold one feature and call that the prediction.

    ``column > threshold`` (or ``>=`` when ``inclusive``) becomes the positive
    class. ``predict_proba`` returns the rule's own 0/1 output as a degenerate
    probability so the rule can be scored with the same code path as a real
    model; its ROC-AUC is therefore a two-point curve, not a ranking quality.
    """

    def __init__(self, column, threshold=0.0, inclusive=False):
        self.column = column
        self.threshold = threshold
        self.inclusive = inclusive

    def fit(self, X, y=None):  # noqa: N803 - sklearn naming convention
        return self

    def predict(self, X):  # noqa: N803
        values = np.asarray(X[self.column], dtype="float64")
        hit = values >= self.threshold if self.inclusive else values > self.threshold
        return hit.astype("int64")

    def predict_proba(self, X):  # noqa: N803
        positive = self.predict(X).astype("float64")
        return np.column_stack([1.0 - positive, positive])

    @property
    def description(self):
        operator = ">=" if self.inclusive else ">"
        return f"{self.column} {operator} {self.threshold:g}"


def build_baselines(seed, rule_column, rule_threshold, rule_label, inclusive=False):
    """The three baselines for one task, keyed by their report label."""
    return {
        "Majority class": {
            "estimator": DummyClassifier(strategy="most_frequent"),
            "description": "always predicts the most common training label",
        },
        "Stratified random": {
            "estimator": DummyClassifier(strategy="stratified", random_state=seed),
            "description": "random guess at the training base rate (chance floor)",
        },
        rule_label: {
            "estimator": RuleBaseline(rule_column, rule_threshold, inclusive=inclusive),
            "description": f"one-line analyst heuristic: {rule_column}"
                           f"{' >=' if inclusive else ' >'} {rule_threshold:g}",
        },
    }


def predict_with_scores(estimator, X):  # noqa: N803
    """Return ``(labels, positive-class scores or None)`` for any estimator."""
    labels = np.asarray(estimator.predict(X))
    if hasattr(estimator, "predict_proba"):
        try:
            return labels, np.asarray(estimator.predict_proba(X))[:, 1]
        except (AttributeError, NotImplementedError, ValueError):
            return labels, None
    return labels, None
