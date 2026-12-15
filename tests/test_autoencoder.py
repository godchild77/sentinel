"""Autoencoder tests on SYNTHETIC data only (never used for reported metrics)."""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from sklearn.metrics import roc_auc_score  # noqa: E402

from sentinel.models.artifacts import ModelBundle, load_bundle, save_bundle  # noqa: E402
from sentinel.models.autoencoder import AutoencoderDetector  # noqa: E402
from sentinel.models.baselines import make_model  # noqa: E402

D = 12


def _make(n_normal=3000, n_attack=300, seed=0):
    """Normal flows live on a 3-dimensional surface inside 12 dimensions; attacks do not."""
    rng = np.random.default_rng(seed)
    mix = rng.normal(size=(3, D))
    normal = rng.normal(size=(n_normal, 3)) @ mix + 0.05 * rng.normal(size=(n_normal, D))
    attack = rng.normal(size=(n_attack, D)) * 1.5
    X = pd.DataFrame(np.vstack([normal, attack]), columns=[f"f{i}" for i in range(D)])
    y = np.r_[np.zeros(n_normal, int), np.ones(n_attack, int)]
    return X, y


def _fast(**kw):
    return AutoencoderDetector(hidden=(16,), bottleneck=3, epochs=25, batch_size=128,
                               patience=5, **kw)


def test_separates_off_manifold_attacks():
    X, y = _make()
    det = _fast().fit(X, y)
    assert roc_auc_score(y, det.anomaly_score(X)) > 0.95


def test_benign_only_uses_only_benign_rows():
    X, y = _make()
    det = _fast().fit(X, y)
    n_benign = int((y == 0).sum())
    assert det.n_fit_rows_ + max(int(n_benign * det.holdout_fraction), 1) == n_benign


def test_benign_only_without_benign_rows_raises():
    X, _ = _make(n_normal=50, n_attack=50)
    with pytest.raises(ValueError, match="no benign"):
        _fast().fit(X, np.ones(len(X), int))


def test_scores_in_unit_interval_and_monotone_with_error():
    X, y = _make()
    det = _fast().fit(X, y)
    s = det.predict_proba(X)[:, 1]
    assert ((s > 0) & (s < 1)).all()
    err = det.anomaly_score(X)
    assert np.array_equal(np.argsort(err, kind="stable"), np.argsort(s, kind="stable"))


def test_same_seed_gives_same_scores():
    X, y = _make(n_normal=600, n_attack=60)
    a = _fast(seed=7).fit(X, y).anomaly_score(X)
    b = _fast(seed=7).fit(X, y).anomaly_score(X)
    assert np.allclose(a, b, atol=1e-5)


def test_feature_errors_average_to_row_error():
    X, y = _make(n_normal=600, n_attack=60)
    det = _fast().fit(X, y)
    fe = det.feature_errors(X)
    assert fe.shape == X.shape
    assert np.allclose(fe.mean(axis=1), det.anomaly_score(X), rtol=1e-4, atol=1e-6)
    top = det.top_error_features(X.iloc[:2], k=3)
    assert len(top) == 2 and len(top[0]) == 3 and top[0][0][0] in X.columns


def test_extreme_values_are_clipped_not_exploding():
    X, y = _make(n_normal=600, n_attack=60)
    det = _fast(clip=5.0).fit(X, y)
    huge = X.iloc[:3].copy() * 1e6
    assert np.isfinite(det.anomaly_score(huge)).all()


def test_nan_input_is_rejected():
    X, y = _make(n_normal=600, n_attack=60)
    det = _fast().fit(X, y)
    bad = X.iloc[:2].copy()
    bad.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        det.anomaly_score(bad)


def test_bundle_round_trip(tmp_path):
    X, y = _make(n_normal=600, n_attack=60)
    det = _fast().fit(X, y)
    bundle = ModelBundle("autoencoder_benign", det, list(X.columns), 0.5)
    path = save_bundle(bundle, tmp_path / "ae.joblib")
    again = load_bundle(path)
    assert np.allclose(bundle.score(X), again.score(X), atol=1e-6)


def test_factory_names():
    det = make_model("autoencoder_all", np.array([0, 1]))
    assert isinstance(det, AutoencoderDetector) and det.benign_only is False
    assert make_model("autoencoder_benign", np.array([0, 1])).benign_only is True


def test_works_inside_train_pipeline():
    from sentinel.models.train import fit_and_score

    X, y = _make(n_normal=1500, n_attack=150)
    labels = np.where(y == 0, "BENIGN", "ATTACK")
    res, model, thr = fit_and_score("autoencoder_benign", X, y, X, y, labels)
    assert res["val_at_best_f1"]["roc_auc"] > 0.9
    assert 0 < thr < 1 and isinstance(model, AutoencoderDetector)
