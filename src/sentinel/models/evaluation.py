"""Evaluation for rare-event detection.

Why not accuracy? If 83% of flows are benign, a model that always says "benign" is 83%
accurate and catches zero attacks. We use metrics that look at the attack class directly.

Vocabulary (attack = "positive"):
  TP  attack correctly flagged          FP  benign wrongly flagged  (false alarm)
  FN  attack missed                     TN  benign correctly ignored
  precision = TP / (TP + FP)   "when we raise an alarm, how often is it real?"
  recall    = TP / (TP + FN)   "of all real attacks, how many did we catch?"
  F1        = harmonic mean of precision and recall
  ROC-AUC   = P(random attack scores higher than random benign)
  PR-AUC    = average precision; summarises the precision/recall trade-off, and is the more
              honest summary when positives are rare.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)


def _check_binary(y_true: np.ndarray) -> None:
    if len(np.unique(y_true)) < 2:
        raise ValueError("y_true needs both classes (0 and 1) to compute ranking metrics")


def compute_binary_metrics(y_true, y_score, threshold: float = 0.5) -> dict:
    """Metrics at one decision threshold, plus threshold-free ROC-AUC / PR-AUC."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype="float64")
    _check_binary(y_true)

    pred = (y_score >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fp / (fp + tn) if (fp + tn) else 0.0,
        "accuracy": (tp + tn) / len(y_true),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "brier": brier_score(y_true, y_score),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def calibration_table(y_true, y_score, bins: int = 10) -> pd.DataFrame:
    """Do scores behave like probabilities?

    Group flows by predicted score; in each group compare the AVERAGE predicted score with the
    ACTUAL attack rate. A calibrated model that says 0.8 is right about 80% of the time.
    Class weighting (class_weight / scale_pos_weight) inflates scores, so weighted models are
    usually over-confident here even when their ranking (PR-AUC) is excellent.
    """
    y = np.asarray(y_true).astype(int)
    s = np.clip(np.asarray(y_score, dtype="float64"), 0.0, 1.0)
    idx = np.minimum((s * bins).astype(int), bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        if m.any():
            rows.append({
                "bin": f"{b / bins:.1f}-{(b + 1) / bins:.1f}",
                "n": int(m.sum()),
                "mean_predicted": float(s[m].mean()),
                "observed_attack_rate": float(y[m].mean()),
            })
    return pd.DataFrame(rows)


def brier_score(y_true, y_score) -> float:
    """Mean squared error between score and 0/1 outcome. 0 is perfect; lower is better."""
    y = np.asarray(y_true).astype(float)
    s = np.clip(np.asarray(y_score, dtype="float64"), 0.0, 1.0)
    return float(np.mean((s - y) ** 2))


def best_threshold_for_f1(y_true, y_score) -> tuple[float, float]:
    """Threshold that maximises F1. Choose it on VALIDATION data, never on test."""
    y_true = np.asarray(y_true).astype(int)
    _check_binary(y_true)
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    p, r = precision[:-1], recall[:-1]            # last point has no threshold
    denom = p + r
    f1 = np.divide(2 * p * r, denom, out=np.zeros_like(denom), where=denom > 0)
    i = int(np.argmax(f1))
    return float(thresholds[i]), float(f1[i])


def threshold_for_min_precision(y_true, y_score, min_precision: float) -> float | None:
    """Lowest-alarm-noise operating point: highest recall subject to precision >= target.

    Security teams usually think in these terms: 'at most 1 false alarm in 10'.
    Returns None if no threshold reaches the target precision.
    """
    y_true = np.asarray(y_true).astype(int)
    _check_binary(y_true)
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    ok = precision[:-1] >= min_precision
    if not ok.any():
        return None
    best_recall = recall[:-1][ok].max()
    candidates = thresholds[ok & (recall[:-1] == best_recall)]
    return float(candidates.max())


def per_class_detection_rate(labels, y_pred) -> pd.DataFrame:
    """For each ground-truth class: how many rows, and what share were flagged as attack.

    For BENIGN the share is the false-positive rate; for attack classes it is recall.
    Tiny classes (Heartbleed, SQL injection) have so few test rows that their numbers are
    noisy: read them as anecdotes, not statistics.
    """
    df = pd.DataFrame({"label": np.asarray(labels), "flagged": np.asarray(y_pred).astype(int)})
    out = df.groupby("label")["flagged"].agg(rows="size", flagged_rate="mean")
    return out.sort_values("rows", ascending=False)


def threshold_for_fpr(y_true, y_score, max_fpr: float) -> float:
    """Threshold that flags about `max_fpr` of the BENIGN flows (score >= threshold is an alert).

    Lets two detectors be compared at the SAME false-alarm rate. Without this, a detector that
    raises more alarms looks better at catching attacks simply because it alarms more.
    Ties can make the real rate slightly different from the target.
    """
    y_true = np.asarray(y_true).astype(int)
    _check_binary(y_true)
    if not 0 < max_fpr < 1:
        raise ValueError("max_fpr must be between 0 and 1 (exclusive)")
    benign = np.asarray(y_score)[y_true == 0]
    return float(np.quantile(benign, 1.0 - max_fpr, method="higher"))

