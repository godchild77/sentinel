"""End-to-end Phase 4 on SYNTHETIC data: prepare -> train -> save -> replay -> incidents."""
import json

import pandas as pd
import pytest

from sentinel.config import Settings
from sentinel.data.prepare import run
from sentinel.models.artifacts import ModelBundle, save_bundle
from sentinel.models.train import fit_and_score, load_split
from sentinel.service.correlation import CorrelationConfig
from sentinel.service.replay import run_replay


@pytest.fixture
def prepared(raw_dir, tmp_path):
    st = Settings()
    st.data.raw_dir = raw_dir
    st.data.processed_dir = tmp_path / "proc"
    run(st)
    Xtr, ytr, ltr = load_split(tmp_path / "proc" / "train.parquet")
    Xva, yva, lva = load_split(tmp_path / "proc" / "val.parquet")
    _, model, thr = fit_and_score("random_forest", Xtr, ytr, Xva, yva, lva)
    bundle = ModelBundle("rf", model, list(Xtr.columns), thr)
    bundle_path = save_bundle(bundle, tmp_path / "rf.joblib")
    return tmp_path, bundle_path


def test_replay_builds_alerts_incidents_and_report(prepared):
    tmp, bundle = prepared
    report_path = tmp / "report.json"
    rep = run_replay(bundle, tmp / "proc", "val", f"sqlite:///{tmp / 'db.sqlite'}",
                     cfg=CorrelationConfig(gap_seconds=3600), report_path=report_path)
    assert rep["stored"]["alerts"] > 0 and rep["stored"]["incidents"] > 0
    assert rep["stored"]["incidents"] <= rep["stored"]["alerts"]
    g = rep["grouping_evaluation"]
    assert g["real_attack_alerts"] + g["false_alarm_alerts"] == rep["stored"]["alerts"]
    assert json.loads(report_path.read_text())["split"] == "val"


def test_replay_refuses_to_duplicate_into_a_used_database_without_reset(prepared):
    tmp, bundle = prepared
    url = f"sqlite:///{tmp / 'db.sqlite'}"
    run_replay(bundle, tmp / "proc", "val", url)
    with pytest.raises(RuntimeError, match="--reset"):
        run_replay(bundle, tmp / "proc", "val", url)
    again = run_replay(bundle, tmp / "proc", "val", url, reset=True)
    assert again["stored"]["alerts"] > 0


def test_replay_needs_identity_files(prepared):
    tmp, bundle = prepared
    (tmp / "proc" / "val_identity.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="identity-only"):
        run_replay(bundle, tmp / "proc", "val", f"sqlite:///{tmp / 'db.sqlite'}")


def test_max_rows_takes_earliest_flows(prepared):
    tmp, bundle = prepared
    full = pd.read_parquet(tmp / "proc" / "val_identity.parquet")
    rep = run_replay(bundle, tmp / "proc", "val", f"sqlite:///{tmp / 'db.sqlite'}", max_rows=10)
    assert rep["detector_on_replayed_flows"]["flows_scored"] == 10 < len(full)
