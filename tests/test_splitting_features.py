import numpy as np
import pandas as pd
import pytest

from sentinel.data.cleaning import clean_flows, get_feature_columns
from sentinel.data.loader import load_cic_ids2017
from sentinel.data.splitting import split_dataset
from sentinel.features.pipeline import FlowFeatureEngineer, build_feature_pipeline


@pytest.fixture
def clean(raw_dir):
    return clean_flows(load_cic_ids2017(raw_dir))[0]


@pytest.mark.parametrize("strategy", ["stratified_random", "stratified_temporal"])
def test_splits_are_disjoint_complete_and_stratified(clean, strategy):
    s = split_dataset(clean, strategy, 0.7, 0.15, seed=0)
    ids = [set(p.index) for p in (s.train, s.val, s.test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert sum(len(i) for i in ids) == len(clean)
    # every class (even the 10-row rare one) is present in every split
    for part in (s.train, s.val, s.test):
        assert set(part["label"]) == set(clean["label"])


def test_temporal_split_never_trains_on_the_future(clean):
    s = split_dataset(clean, "stratified_temporal")
    for label in clean["label"].unique():
        tr = s.train.loc[s.train.label == label, "timestamp"].max()
        va = s.val.loc[s.val.label == label, "timestamp"]
        te = s.test.loc[s.test.label == label, "timestamp"]
        assert tr <= va.min() and va.max() <= te.min()


def test_no_feature_duplicates_cross_splits(clean):
    feats = get_feature_columns(clean)
    s = split_dataset(clean, "stratified_random", seed=1)
    tr = set(map(tuple, s.train[feats].to_numpy()))
    te = set(map(tuple, s.test[feats].to_numpy()))
    assert not (tr & te)


def test_split_is_deterministic(clean):
    a = split_dataset(clean, "stratified_random", seed=7)
    b = split_dataset(clean, "stratified_random", seed=7)
    assert a.train.index.equals(b.train.index)


def test_bad_fractions_rejected(clean):
    with pytest.raises(ValueError):
        split_dataset(clean, train_frac=0.9, val_frac=0.2)


def test_pipeline_learns_statistics_from_train_only(clean):
    feats = get_feature_columns(clean)
    s = split_dataset(clean, "stratified_random", seed=3)
    pipe = build_feature_pipeline().fit(s.train[feats])
    z_train = pipe.transform(s.train[feats])
    assert np.allclose(z_train.mean(), 0, atol=1e-8)          # centred on TRAIN...
    z_test = pipe.transform(s.test[feats])
    assert not np.allclose(z_test.mean(), 0, atol=1e-8)       # ...so test is NOT exactly centred


def test_pipeline_drops_constant_adds_ratios_and_handles_serving_inf(clean):
    feats = get_feature_columns(clean)
    pipe = build_feature_pipeline().fit(clean[feats])
    out = pipe.transform(clean[feats])
    assert "bwd_psh_flags" not in out.columns               # constant in train
    assert "fwd_bytes_per_packet" in out.columns
    bad = clean[feats].head(2).copy()
    bad.loc[bad.index[0], "flow_bytes_s"] = np.inf          # can occur at serving time
    assert np.isfinite(pipe.transform(bad).to_numpy()).all()


def test_safe_ratio_zero_denominator():
    df = pd.DataFrame({
        "total_fwd_packets": [0, 4], "total_backward_packets": [0, 2],
        "total_length_of_fwd_packets": [0, 400], "total_length_of_bwd_packets": [0, 0],
    })
    out = FlowFeatureEngineer().fit(df).transform(df)
    assert out["fwd_bytes_per_packet"].tolist() == [0.0, 100.0]
    assert np.isfinite(out.to_numpy()).all()
