import numpy as np
import pytest

from sentinel.config import Settings
from sentinel.data.prepare import run as prepare_run
from sentinel.models.evaluation import (
    best_threshold_for_f1,
    compute_binary_metrics,
    per_class_detection_rate,
    threshold_for_min_precision,
)
from sentinel.models.train import load_split, run_model, stratified_subsample

# Hand-computed example (see LEARNING_LOG): 4 benign, 4 attack.
Y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
S = np.array([0.1, 0.4, 0.35, 0.8, 0.9, 0.7, 0.2, 0.6])


def test_metrics_match_hand_calculation():
    m = compute_binary_metrics(Y, S, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (3, 1, 1, 3)
    assert m["precision"] == pytest.approx(0.75) and m["recall"] == pytest.approx(0.75)
    assert m["f1"] == pytest.approx(0.75)
    # ROC-AUC = share of (attack, benign) pairs where the attack scores higher = 11/16
    assert m["roc_auc"] == pytest.approx(11 / 16)
    # PR-AUC (average precision) = 0.25 * (1 + 2/3 + 3/4 + 4/7)
    assert m["pr_auc"] == pytest.approx(0.25 * (1 + 2 / 3 + 3 / 4 + 4 / 7))


def test_accuracy_trap_majority_class():
    y = np.array([0] * 95 + [1] * 5)
    m = compute_binary_metrics(y, np.zeros(100), 0.5)    # "always benign"
    assert m["accuracy"] == pytest.approx(0.95) and m["recall"] == 0.0 and m["f1"] == 0.0


def test_thresholds():
    thr, f1 = best_threshold_for_f1(Y, S)
    assert f1 >= compute_binary_metrics(Y, S, 0.5)["f1"]
    assert compute_binary_metrics(Y, S, thr)["f1"] == pytest.approx(f1)
    assert threshold_for_min_precision(Y, S, 1.0) == pytest.approx(0.9)
    assert threshold_for_min_precision(Y[[0, 1, 4]], np.array([0.9, 0.8, 0.1]), 1.0) is None


def test_single_class_is_rejected():
    with pytest.raises(ValueError):
        compute_binary_metrics([0, 0, 0], [0.1, 0.2, 0.3])


def test_per_class_detection_rate():
    out = per_class_detection_rate(["BENIGN", "BENIGN", "DDoS", "DDoS"], [0, 1, 1, 1])
    assert out.loc["BENIGN", "flagged_rate"] == 0.5 and out.loc["DDoS", "flagged_rate"] == 1.0


@pytest.fixture
def processed(raw_dir, tmp_path):
    st = Settings()
    st.data.raw_dir, st.data.processed_dir = raw_dir, tmp_path / "proc"
    prepare_run(st)
    return tmp_path / "proc"


@pytest.mark.parametrize("name", ["dummy", "logreg", "random_forest"])
def test_trainer_end_to_end_on_synthetic_data(processed, name):
    Xtr, ytr, ltr = load_split(processed / "train.parquet")
    Xva, yva, lva = load_split(processed / "val.parquet")
    Xte, yte, lte = load_split(processed / "test.parquet")
    assert "label" not in Xtr.columns and "is_attack" not in Xtr.columns
    r = run_model(name, Xtr, ytr, Xva, yva, lva, Xte, yte, lte)
    assert "test_at_val_best_f1_threshold" in r
    if name == "dummy":
        assert r["val_at_0.5"]["recall"] == 0.0        # majority-class model catches nothing
        assert r["val_at_0.5"]["roc_auc"] == pytest.approx(0.5)


def test_xgboost_runs(processed):
    pytest.importorskip("xgboost")
    Xtr, ytr, _ = load_split(processed / "train.parquet")
    Xva, yva, lva = load_split(processed / "val.parquet")
    assert run_model("xgboost", Xtr, ytr, Xva, yva, lva)["val_at_0.5"]["roc_auc"] > 0.5


def test_drop_features_and_subsample(processed):
    X, y, lab = load_split(processed / "train.parquet", drop_features=("destination_port",))
    assert "destination_port" not in X.columns
    X2, y2, l2 = stratified_subsample(X, y, lab, 100, seed=0)
    assert len(X2) == 100 == len(y2) == len(l2)


@pytest.mark.parametrize("name", ["iforest_benign", "iforest_all"])
def test_isolation_forest_runs_through_trainer(processed, name):
    Xtr, ytr, _ = load_split(processed / "train.parquet")
    Xva, yva, lva = load_split(processed / "val.parquet")
    r = run_model(name, Xtr, ytr, Xva, yva, lva)
    assert 0 <= r["val_at_0.5"]["roc_auc"] <= 1


def test_prepare_can_use_random_split_into_another_folder(raw_dir, tmp_path):
    st = Settings()
    st.data.raw_dir, st.data.processed_dir = raw_dir, tmp_path / "random"
    st.split.strategy = "stratified_random"
    summary = prepare_run(st)
    assert summary["split_strategy"] == "stratified_random"
    assert (tmp_path / "random" / "train.parquet").exists()
