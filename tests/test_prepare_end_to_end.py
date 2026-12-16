import joblib
import pandas as pd

from sentinel.config import Settings
from sentinel.data.prepare import run


def test_prepare_writes_consistent_artifacts(raw_dir, tmp_path):
    st = Settings()
    st.data.raw_dir = raw_dir
    st.data.processed_dir = tmp_path / "out"
    summary = run(st)
    train = pd.read_parquet(tmp_path / "out" / "train.parquet")
    test = pd.read_parquet(tmp_path / "out" / "test.parquet")
    assert list(train.columns) == list(test.columns)
    assert summary["splits"]["train"]["rows"] == len(train)
    assert (tmp_path / "out" / "feature_pipeline.joblib").exists()
    pipe = joblib.load(tmp_path / "out" / "feature_pipeline.joblib")
    assert hasattr(pipe, "transform")


def test_identity_files_line_up_and_identity_only_matches(raw_dir, tmp_path):
    import numpy as np
    import pytest

    from sentinel.data.prepare import run_identity_only

    st = Settings()
    st.data.raw_dir = raw_dir
    st.data.processed_dir = tmp_path / "out"
    run(st)
    out = tmp_path / "out"
    for name in ("train", "val", "test"):
        feats = pd.read_parquet(out / f"{name}.parquet")
        ident = pd.read_parquet(out / f"{name}_identity.parquet")
        assert len(feats) == len(ident)
        needed = {"source_ip", "destination_ip", "timestamp", "destination_port"}
        assert needed <= set(ident.columns)
        assert "label" not in ident.columns          # identity never carries the answer
    # identity-only reproduces the same files and verifies alignment
    before = pd.read_parquet(out / "val_identity.parquet")
    (out / "val_identity.parquet").unlink()
    run_identity_only(st)
    after = pd.read_parquet(out / "val_identity.parquet")
    assert np.array_equal(before["source_ip"].to_numpy(), after["source_ip"].to_numpy())
    # a feature file from a different preparation is detected, not silently mismatched
    bad = pd.read_parquet(out / "val.parquet")
    bad["label"] = bad["label"].iloc[::-1].to_numpy()
    bad.to_parquet(out / "val.parquet")
    with pytest.raises(RuntimeError, match="no longer lines up"):
        run_identity_only(st)
