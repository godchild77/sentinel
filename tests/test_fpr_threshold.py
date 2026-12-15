import numpy as np
import pytest

from sentinel.models.evaluation import threshold_for_fpr


def test_flags_about_the_requested_share_of_benign():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(10_000, int), np.ones(500, int)]
    s = np.r_[rng.uniform(0, 1, 10_000), rng.uniform(0.5, 1.5, 500)]
    thr = threshold_for_fpr(y, s, 0.01)
    assert abs((s[y == 0] >= thr).mean() - 0.01) < 0.002


def test_rejects_bad_rate_and_single_class():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    with pytest.raises(ValueError):
        threshold_for_fpr(y, s, 0.0)
    with pytest.raises(ValueError):
        threshold_for_fpr(np.zeros(4, int), s, 0.1)


def test_fit_and_score_reports_equal_fpr_table():
    from sentinel.models.train import fit_and_score

    rng = np.random.default_rng(1)
    import pandas as pd

    X = pd.DataFrame(rng.normal(size=(600, 4)), columns=list("abcd"))
    y = (X["a"] + 0.3 * rng.normal(size=600) > 0.8).astype(int).to_numpy()
    labels = np.where(y == 0, "BENIGN", "ATTACK")
    res, _, _ = fit_and_score("logreg", X, y, X, y, labels, fpr_target=0.05)
    assert abs(res["val_at_fpr_target"]["false_positive_rate"] - 0.05) < 0.02
    assert "ATTACK" in res["val_per_class_at_fpr"]
