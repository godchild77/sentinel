import numpy as np
import pandas as pd
import pytest

from sentinel.models.artifacts import ModelBundle, load_bundle, save_bundle
from sentinel.models.baselines import make_model
from sentinel.models.evaluation import brier_score, calibration_table, compute_binary_metrics

shap = pytest.importorskip("shap")
from sentinel.models.explain import (  # noqa: E402
    additivity_gap,
    compute_shap,
    explain_row,
    global_importance,
    pick_examples,
)


def data(seed=0, n=600):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=["signal", "noise1", "noise2", "weak", "n3"])
    logit = 2.5 * X["signal"] + 0.5 * X["weak"] - 1.0
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, y


@pytest.mark.parametrize("name", ["xgboost", "random_forest"])
def test_shap_is_additive_and_finds_the_real_signal(name):
    pytest.importorskip("xgboost")
    X, y = data()
    model = make_model(name, y).fit(X, y)
    res = compute_shap(model, X.iloc[:200])
    assert additivity_gap(model, X.iloc[:200], res) < 1e-3          # base + pushes == output
    assert global_importance(res).index[0] == "signal"              # the feature that matters wins
    e = explain_row(res, X.iloc[:200], 0, k=3)
    assert len(e["top_reasons"]) == 3 and e["top_reasons"][0]["direction"] in (
        "toward attack", "toward benign")


def test_shap_rejects_unsupported_models():
    X, y = data()
    with pytest.raises(ValueError):
        compute_shap(make_model("logreg", y).fit(X, y), X.iloc[:10])


def test_hand_computed_shapley_example():
    # v(empty)=0.1, v(A)=0.5, v(B)=0.3, v(AB)=0.8 -> phi_A = (0.4 + 0.5)/2, phi_B = (0.2 + 0.3)/2
    v = {(): 0.1, ("A",): 0.5, ("B",): 0.3, ("A", "B"): 0.8}
    phi_a = 0.5 * (v[("A",)] - v[()]) + 0.5 * (v[("A", "B")] - v[("B",)])
    phi_b = 0.5 * (v[("B",)] - v[()]) + 0.5 * (v[("A", "B")] - v[("A",)])
    assert (phi_a, phi_b) == pytest.approx((0.45, 0.25))
    assert v[()] + phi_a + phi_b == pytest.approx(v[("A", "B")])     # contributions add up


def test_pick_examples():
    y = np.array([1, 1, 0, 0, 1])
    score = np.array([0.9, 0.2, 0.8, 0.1, 0.6])
    ex = pick_examples(y, score, 0.5)
    assert ex == {"true_positive": 0, "false_positive": 2, "false_negative": 1}


def test_bundle_roundtrip_predicts_same(tmp_path):
    X, y = data()
    model = make_model("logreg", y).fit(X, y)
    path = save_bundle(ModelBundle("logreg", model, list(X.columns), 0.4, {"n_train": len(X)}),
                       tmp_path / "m" / "logreg.joblib")
    b = load_bundle(path)
    assert b.threshold == 0.4 and b.feature_names == list(X.columns)
    assert "versions" in b.metadata and "saved_at" in b.metadata
    assert np.allclose(b.score(X), model.predict_proba(X)[:, 1])
    shuffled = X[list(reversed(X.columns))]                          # column order must not matter
    assert np.allclose(b.score(shuffled), b.score(X))


def test_load_bundle_missing_file_is_actionable(tmp_path):
    with pytest.raises(FileNotFoundError, match="--save-model"):
        load_bundle(tmp_path / "nope.joblib")


def test_brier_and_calibration_hand_computed():
    y = [0, 0, 1, 1]
    p = [0.1, 0.2, 0.8, 0.9]
    assert brier_score(y, p) == pytest.approx(0.025)
    t = calibration_table(y, p, bins=2)
    assert t["n"].tolist() == [2, 2]
    assert t["mean_predicted"].tolist() == pytest.approx([0.15, 0.85])
    assert t["observed_attack_rate"].tolist() == [0.0, 1.0]
    assert "brier" in compute_binary_metrics(y, p, 0.5)
