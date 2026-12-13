"""Isolation Forest wrapped so it looks like the other detectors (fit / predict_proba).

Idea: attacks are "few and different", so random cuts isolate them quickly.
Build many random trees. Each cut picks a random feature and a random split value. Count how
many cuts it takes to isolate a flow (its path length h). Short path = easy to isolate =
suspicious.

    score  s(x) = 2 ** ( -E[h(x)] / c(n) )
    c(n)   = 2*H(n-1) - 2*(n-1)/n,   where H(i) ~ ln(i) + 0.5772

c(n) is the average path length of an unsuccessful search in a binary tree of n points; it
normalises the score so that: s near 1 = anomaly, s around 0.5 = typical,
s well below 0.5 = very normal.
scikit-learn's score_samples returns -s, so we negate it back.

Two training modes (both unsupervised, labels are NOT used to learn):
  benign_only=True   learn what "normal" looks like from benign flows only
                     (needs trusted normal data)
  benign_only=False  fit on everything and hope attacks are rare enough to stand out
Weakness to remember: floods (DDoS) are many and similar, so they are not "few and different".
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest


class IsolationForestDetector:
    def __init__(self, benign_only: bool = True, n_estimators: int = 200,
                 max_samples: int = 256, seed: int = 42):
        self.benign_only = benign_only
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.seed = seed

    def fit(self, X, y=None):
        if self.benign_only and y is not None:
            keep = np.flatnonzero(np.asarray(y) == 0)
            if len(keep) == 0:
                raise ValueError("benign_only=True but no benign rows (y == 0) were given")
            X = X.iloc[keep] if hasattr(X, "iloc") else X[keep]
        self.n_fit_rows_ = len(X)
        self.model_ = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=min(self.max_samples, len(X)),
            random_state=self.seed,
            n_jobs=-1,
        ).fit(X)
        return self

    def anomaly_score(self, X) -> np.ndarray:
        """Higher = more anomalous, roughly in (0, 1]; 0.5 is the textbook cut-off."""
        return -self.model_.score_samples(X)

    def predict_proba(self, X) -> np.ndarray:
        s = self.anomaly_score(X)
        return np.column_stack([1.0 - s, s])
