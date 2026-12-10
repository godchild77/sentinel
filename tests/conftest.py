"""SYNTHETIC fixtures that mimic the *format quirks* of CIC-IDS2017.

These numbers are random test data. They are never used to report model performance.
"""
import numpy as np
import pandas as pd
import pytest

RAW_COLUMNS = [
    " Destination Port", " Flow Duration", " Total Fwd Packets", " Total Backward Packets",
    "Total Length of Fwd Packets", " Total Length of Bwd Packets", " Flow Bytes/s",
    " Flow Packets/s", " Fwd Header Length", " Fwd Header Length.1", " Bwd PSH Flags", " Label",
]


def make_raw_frame(n_benign=200, n_ddos=60, n_rare=5, seed=0, with_ids=True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    def block(n, label, scale):
        pk = rng.integers(1, 50, n) * scale
        bk = rng.integers(0, 40, n)
        d = {
            " Destination Port": rng.choice([80, 443, 22], n),
            " Flow Duration": rng.integers(1, 10**6, n),
            " Total Fwd Packets": pk,
            " Total Backward Packets": bk,
            "Total Length of Fwd Packets": pk * rng.integers(40, 1500, n),
            " Total Length of Bwd Packets": bk * rng.integers(40, 1500, n),
            " Flow Bytes/s": rng.random(n) * 1e5,
            " Flow Packets/s": rng.random(n) * 1e3,
            " Fwd Header Length": pk * 20,
            " Fwd Header Length.1": pk * 20,
            " Bwd PSH Flags": 0,
            " Label": label,
        }
        return pd.DataFrame(d)

    df = pd.concat(
        [block(n_benign, "BENIGN", 1), block(n_ddos, "DDoS", 5),
         block(n_rare, "Web Attack \x96 Brute Force", 2)],
        ignore_index=True,
    )
    if with_ids:
        n = len(df)
        df.insert(0, "Flow ID", [f"f{i}" for i in range(n)])
        df.insert(1, " Source IP", [f"10.0.0.{i % 20}" for i in range(n)])
        df.insert(2, " Source Port", rng.integers(1024, 65535, n))
        df.insert(3, " Destination IP", "192.168.10.50")
        ts = pd.Timestamp("2017-07-07 09:00") + pd.to_timedelta(rng.permutation(n) * 90, unit="s")
        # CIC style: 12-hour clock, NO am/pm (so 15:30 is written "3:30"). Platform-neutral.
        df.insert(4, " Timestamp", [
            f"{t.month}/{t.day}/{t.year} {(t.hour % 12) or 12}:{t.minute:02d}" for t in ts
        ])
    return df


@pytest.fixture
def raw_dir(tmp_path):
    """A directory with two CSVs including every known quirk."""
    a = make_raw_frame(seed=1)
    b = make_raw_frame(seed=2)
    a.loc[3, " Flow Bytes/s"] = np.inf          # division by zero duration in the original tool
    a.loc[4, " Flow Packets/s"] = np.nan
    a = pd.concat([a, a.iloc[[10]]], ignore_index=True)   # exact duplicate row
    a = pd.concat([a, pd.DataFrame([{}, {}, {}])], ignore_index=True)  # comma-only rows
    a.to_csv(tmp_path / "Monday.csv", index=False, encoding="latin-1")
    b.to_csv(tmp_path / "Friday.csv", index=False, encoding="latin-1")
    return tmp_path
