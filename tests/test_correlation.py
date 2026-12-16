"""Correlation tests on SYNTHETIC alerts."""
import numpy as np
import pandas as pd

from sentinel.service.correlation import (
    CorrelationConfig,
    assign_incidents,
    evaluate_incidents,
    summarize_incidents,
)

T0 = pd.Timestamp("2017-07-07 10:00:00")


def _alerts(rows):
    df = pd.DataFrame(rows, columns=["src_ip", "sec", "dst_ip", "dst_port", "score"])
    df["ts"] = T0 + pd.to_timedelta(df["sec"], unit="s")
    df["id"] = range(len(df))
    return df


def test_same_source_close_in_time_is_one_incident_and_gap_splits():
    df = _alerts([("1.1.1.1", 0, "9.9.9.9", 80, .9), ("1.1.1.1", 100, "9.9.9.9", 80, .9),
                  ("1.1.1.1", 1000, "9.9.9.9", 80, .9),   # 900 s of silence -> new incident
                  ("2.2.2.2", 50, "9.9.9.9", 80, .9)])    # other source -> own incident
    keyed = assign_incidents(df, CorrelationConfig(gap_seconds=300))
    assert keyed["incident_key"].nunique() == 3
    a = keyed[keyed["src_ip"] == "1.1.1.1"].sort_values("ts")["incident_key"].tolist()
    assert a[0] == a[1] != a[2]


def test_alerts_missing_source_or_time_are_left_out_not_guessed():
    df = _alerts([("1.1.1.1", 0, "9.9.9.9", 80, .9), (None, 5, "9.9.9.9", 80, .9)])
    df.loc[0, "ts"] = pd.NaT
    keyed = assign_incidents(df)
    assert (keyed["incident_key"] == -1).all()
    assert summarize_incidents(keyed).empty


def test_port_scan_host_sweep_repeat_and_isolated_patterns():
    rows = []
    rows += [("10.0.0.1", i, "9.9.9.9", 1000 + i, .9) for i in range(30)]          # many ports
    rows += [("10.0.0.2", i, f"9.9.9.{i}", 80, .9) for i in range(30)]             # many hosts
    rows += [("10.0.0.3", i, "9.9.9.9", 22, .9) for i in range(40)]                # one target
    rows += [("10.0.0.4", 0, "9.9.9.9", 80, .9)]                                   # one alert
    rows += [("10.0.0.5", i, f"9.9.9.{i % 3}", 80 + i % 4, .9) for i in range(10)]  # mixed
    keyed = assign_incidents(_alerts(rows))
    inc = summarize_incidents(keyed).set_index("src_ip")
    assert inc.loc["10.0.0.1", "pattern"] == "port-scan-like"
    assert inc.loc["10.0.0.2", "pattern"] == "host-sweep-like"
    assert inc.loc["10.0.0.3", "pattern"] == "repeated-single-target"
    assert inc.loc["10.0.0.4", "pattern"] == "isolated"
    assert inc.loc["10.0.0.5", "pattern"] == "mixed"
    assert inc.loc["10.0.0.1", "severity"] == "high"
    assert inc.loc["10.0.0.4", "severity"] == "low"
    assert inc.loc["10.0.0.5", "severity"] == "medium"


def test_incident_statistics():
    df = _alerts([("1.1.1.1", 0, "9.9.9.9", 80, .6), ("1.1.1.1", 60, "9.9.9.9", 81, .8),
                  ("1.1.1.1", 120, "9.9.9.8", 80, 1.0)])
    inc = summarize_incidents(assign_incidents(df)).iloc[0]
    assert inc["alert_count"] == 3 and inc["distinct_dst_ips"] == 2
    assert inc["distinct_dst_ports"] == 2 and inc["duration_s"] == 120
    assert abs(inc["max_score"] - 1.0) < 1e-9 and abs(inc["mean_score"] - 0.8) < 1e-9


def test_correlation_never_reads_labels():
    rng = np.random.default_rng(0)
    rows = [(f"10.0.0.{i % 4}", int(rng.integers(0, 2000)), "9.9.9.9", int(rng.integers(1, 40)),
             float(rng.random())) for i in range(200)]
    a = _alerts(rows)
    b = a.assign(is_attack=rng.random(len(a)) > .5, true_label="X")
    ka, kb = assign_incidents(a), assign_incidents(b)
    assert (ka["incident_key"].to_numpy() == kb["incident_key"].to_numpy()).all()
    sa, sb = summarize_incidents(ka), summarize_incidents(kb)
    assert sa["pattern"].tolist() == sb["pattern"].tolist()


def test_evaluation_counts_pure_and_false_alarm_incidents():
    df = _alerts([("1.1.1.1", i, "9.9.9.9", 80, .9) for i in range(5)]
                 + [("2.2.2.2", i, "9.9.9.9", 80, .9) for i in range(4)])
    df["is_attack"] = [True] * 5 + [False] * 4
    df["true_label"] = ["DoS Hulk"] * 5 + ["BENIGN"] * 4
    keyed = assign_incidents(df)
    inc = summarize_incidents(keyed)
    ev = evaluate_incidents(keyed, inc)
    assert ev["incidents"] == 2 and ev["alerts_per_incident"] == 4.5
    assert ev["incidents_all_false_alarms"] == 1
    assert ev["incidents_at_least_90pct_real_attack"] == 1
    assert ev["real_attack_alerts_in_incidents_of_min_size_or_more"] == 1.0
