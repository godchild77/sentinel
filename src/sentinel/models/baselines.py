"""Model factory. Each model is deliberately simple and explained below.

* dummy         Always predicts the majority class. Exists to prove accuracy is a trap.
* logreg        Linear model: score = sigmoid(w.x + b). Fast, interpretable baseline.
* random_forest Many decision trees on random subsets, votes averaged. Handles non-linear
                interactions and needs no scaling.
* iforest_*     Isolation Forest (unsupervised anomaly detector, see models/anomaly.py):
                iforest_benign learns from benign rows only; iforest_all ignores labels completely.
* xgboost       Trees built one after another, each fixing the previous trees' mistakes
                (gradient boosting). Usually the strongest tabular model.

Class imbalance: attacks are the minority, so we re-weight the loss so that a missed attack
costs more than a false alarm (class_weight / scale_pos_weight). Alternatives (resampling,
SMOTE) are discussed in LEARNING_LOG; weighting is the simplest and leaks nothing.
"""
from __future__ import annotations

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

MODEL_NAMES = ("dummy", "logreg", "random_forest", "xgboost", "iforest_benign", "iforest_all")


def make_model(name: str, y_train: np.ndarray, seed: int = 42):
    if name == "dummy":
        return DummyClassifier(strategy="prior")
    if name == "logreg":
        return LogisticRegression(class_weight="balanced", max_iter=300)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=100, min_samples_leaf=2, class_weight="balanced_subsample",
            n_jobs=-1, random_state=seed,
        )
    if name == "xgboost":
        from xgboost import XGBClassifier  # optional heavy import

        pos = max(int((y_train == 1).sum()), 1)
        neg = int((y_train == 0).sum())
        return XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8,
            tree_method="hist", scale_pos_weight=neg / pos, n_jobs=-1,
            random_state=seed, eval_metric="aucpr",
        )
    if name in ("iforest_benign", "iforest_all"):
        from sentinel.models.anomaly import IsolationForestDetector

        return IsolationForestDetector(benign_only=(name == "iforest_benign"), seed=seed)
    raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")
