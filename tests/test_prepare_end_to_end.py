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
