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


def test_loader_drops_comma_only_rows_instead_of_inventing_a_nan_attack_class(raw_dir):
    df = load_cic_ids2017(raw_dir)
    assert "nan" not in set(df["label"].str.lower())
    assert df["label"].notna().all()
    assert len(df) == 2 * (200 + 60 + 5) + 1       # two files + the one exact duplicate row


def test_loader_restores_afternoon_hours_lost_without_am_pm(raw_dir):
    df = load_cic_ids2017(raw_dir)
    hours = set(df["timestamp"].dt.hour)
    # fixture flows run 09:00-15:xx; without the fix we would see hours 1-3 instead of 13-15
    assert min(hours) >= 9 and max(hours) >= 13
    assert not (hours & {1, 2, 3, 4, 5, 6, 7})


def test_fix_ambiguous_hours_rules():
    import pandas as pd

    from sentinel.data.loader import fix_ambiguous_hours
    ts = pd.Series(pd.to_datetime(["2017-07-07 03:30", "2017-07-07 09:10",
                                   "2017-07-07 12:05", "2017-07-07 05:59"]))
    assert fix_ambiguous_hours(ts).dt.hour.tolist() == [15, 9, 12, 17]


def test_profile_reports_timestamp_hours(raw_dir):
    from sentinel.data.profile import profile_flows
    prof = profile_flows(load_cic_ids2017(raw_dir))
    assert "timestamp_hour_counts" in prof and sum(prof["timestamp_hour_counts"].values()) > 0
    assert "nan" not in {k.lower() for k in prof["class_counts"]}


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
