import numpy as np
import pytest

from sentinel.data.cleaning import clean_flows, get_feature_columns
from sentinel.data.loader import load_cic_ids2017
from sentinel.data.schema import NormalizedEvent, canonical_name, clean_label


def test_canonical_name():
    assert canonical_name(" Flow Bytes/s ") == "flow_bytes_s"
    assert canonical_name("Fwd Header Length.1") == "fwd_header_length_1"


def test_clean_label_fixes_non_ascii_dash():
    assert clean_label("Web Attack \x96 Brute Force") == "Web Attack - Brute Force"
    assert clean_label("Web Attack � Brute Force") == "Web Attack - Brute Force"
    assert clean_label("BENIGN") == "BENIGN"


def test_loader_canonicalises_and_dedupes_header_columns(raw_dir):
    df = load_cic_ids2017(raw_dir)
    assert "flow_bytes_s" in df.columns and "label" in df.columns
    assert "fwd_header_length_1" not in df.columns        # identical duplicate dropped
    assert set(df["source_file"]) == {"Monday.csv", "Friday.csv"}
    assert "Web Attack - Brute Force" in set(df["label"])
    assert df["is_attack"].sum() > 0 and not df.loc[df.label == "BENIGN", "is_attack"].any()
    assert np.issubdtype(df["timestamp"].dtype, np.datetime64)


def test_loader_missing_dir_gives_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Download CIC-IDS2017"):
        load_cic_ids2017(tmp_path / "nope")


def test_identity_and_meta_columns_are_not_features(raw_dir):
    feats = get_feature_columns(load_cic_ids2017(raw_dir))
    for bad in ("source_ip", "source_port", "timestamp", "label", "is_attack", "flow_id"):
        assert bad not in feats
    assert "flow_duration" in feats


def test_cleaning_removes_inf_nan_and_duplicates_with_audit(raw_dir):
    df = load_cic_ids2017(raw_dir)
    clean, rep = clean_flows(df)
    feats = get_feature_columns(clean)
    assert np.isfinite(clean[feats].to_numpy()).all()
    assert rep.inf_cells_replaced == 1
    assert rep.rows_dropped_nan == 2          # the inf row and the NaN row
    assert rep.rows_dropped_duplicate == 1
    assert rep.rows_in - rep.rows_dropped_nan - rep.rows_dropped_duplicate == rep.rows_out


def test_normalized_event_roundtrip():
    e = NormalizedEvent(event_id="x1", source_ip="10.0.0.1", features={"a": 1.0}, is_attack=False)
    assert NormalizedEvent.model_validate_json(e.model_dump_json()) == e
