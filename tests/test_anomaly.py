import numpy as np
import pandas as pd
import pytest

from sentinel.models.anomaly import IsolationForestDetector
from sentinel.models.baselines import make_model
from sentinel.models.evaluation import compute_binary_metrics


def blobs(seed=0, n_benign=1500, n_attack=60):
    rng = np.random.default_rng(seed)
    benign = rng.normal(0, 1, size=(n_benign, 6))
    attack = rng.normal(6, 0.5, size=(n_attack, 6))             # far away, few: easy to isolate
    X = pd.DataFrame(np.vstack([benign, attack]), columns=list("abcdef"))
    y = np.r_[np.zeros(n_benign), np.ones(n_attack)].astype(int)
    return X, y


def test_isolation_forest_scores_isolated_points_higher():
    X, y = blobs()
    det = IsolationForestDetector(benign_only=True).fit(X, y)
    s = det.anomaly_score(X)
    assert s[y == 1].mean() > s[y == 0].mean() + 0.1
    assert compute_binary_metrics(y, s, 0.5)["roc_auc"] > 0.95


def test_benign_only_uses_only_benign_rows_and_all_uses_everything():
    X, y = blobs()
    assert IsolationForestDetector(benign_only=True).fit(X, y).n_fit_rows_ == (y == 0).sum()
    assert IsolationForestDetector(benign_only=False).fit(X, y).n_fit_rows_ == len(X)


def test_predict_proba_shape_range_and_factory():
    X, y = blobs()
    det = make_model("iforest_benign", y).fit(X, y)
    p = det.predict_proba(X)
    assert p.shape == (len(X), 2) and np.allclose(p.sum(axis=1), 1.0)
    assert 0 <= p[:, 1].min() and p[:, 1].max() <= 1.0


def test_benign_only_without_benign_rows_is_rejected():
    X, y = blobs()
    with pytest.raises(ValueError):
        IsolationForestDetector(benign_only=True).fit(X, np.ones(len(X), dtype=int))


def test_c_n_normalisation_matches_hand_calculation():
    # c(256) = 2*(ln(255)+0.5772) - 2*255/256 ~ 10.245 ; E[h]=3 -> s ~ 0.816 ; E[h]=c(n) -> 0.5
    c = 2 * (np.log(255) + 0.5772) - 2 * 255 / 256
    assert c == pytest.approx(10.245, abs=0.01)
    assert 2 ** (-3 / c) == pytest.approx(0.816, abs=0.002)
    assert 2 ** (-c / c) == pytest.approx(0.5)
