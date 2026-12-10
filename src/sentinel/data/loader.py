"""Load CIC-IDS2017 CSVs into one canonical DataFrame.

Two public variants exist; we support both:
  * 'MachineLearningCVE'  - features + Label only (no IPs / timestamps)
  * 'TrafficLabelling'    - adds Flow ID, Source/Destination IP, Source Port, Timestamp
Incident correlation (Phase 4) needs IPs and time, so TrafficLabelling is preferred.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from sentinel.data.schema import (
    IDENTITY_COLS,
    IS_ATTACK_COL,
    LABEL_COL,
    META_COLS,
    SOURCE_FILE_COL,
    TIME_COL,
    canonical_name,
    clean_label,
)

log = logging.getLogger(__name__)

DOWNLOAD_HINT = (
    "No CSV files found in {path}.\n"
    "Download CIC-IDS2017 yourself from the official page "
    "(https://www.unb.ca/cic/datasets/ids-2017.html), unzip, and place the CSV files in that "
    "folder (or set SENTINEL_DATA_DIR)."
)


# CIC timestamps are written on a 12-hour clock WITHOUT am/pm ("7/7/2017 3:30" can be 03:30 or
# 15:30). The captures ran roughly 09:00-17:00 each day, so hours 1-7 are afternoon. Found in
# EDA: hours 13-17 never appear while hours 1-5 hold ~1.5M flows. Heuristic, documented in
# ARCHITECTURE.md D-012. Hour 12 is already correct (noon); hours 8-11 are morning.
PM_BELOW_HOUR = 8


def fix_ambiguous_hours(ts: pd.Series, pm_below_hour: int = PM_BELOW_HOUR) -> pd.Series:
    is_pm = ts.dt.hour < pm_below_hour
    n = int(is_pm.sum())
    if n:
        log.info("Timestamps: shifted %d flows (hour < %d) by +12h (no AM/PM in source)",
                 n, pm_below_hour)
    return ts.where(~is_pm, ts + pd.Timedelta(hours=12))


def _read_one(path: Path, nrows: int | None) -> pd.DataFrame:
    # latin-1 never fails to decode; the odd dash byte is handled in clean_label().
    df = pd.read_csv(path, encoding="latin-1", low_memory=False, nrows=nrows)
    df.columns = [canonical_name(c) for c in df.columns]

    # 'Fwd Header Length' appears twice in the originals; keep one copy if identical.
    dup = "fwd_header_length_1"
    if dup in df.columns:
        if "fwd_header_length" in df.columns and df[dup].equals(df["fwd_header_length"]):
            df = df.drop(columns=dup)
        else:
            log.warning("%s: %s differs from fwd_header_length; keeping both", path.name, dup)
    df[SOURCE_FILE_COL] = path.name
    return df


def load_cic_ids2017(
    raw_dir: Path | str, max_rows_per_file: int | None = None
) -> pd.DataFrame:
    """Read every CSV under raw_dir. `max_rows_per_file` is for quick dev runs only."""
    raw_dir = Path(raw_dir)
    files = sorted(raw_dir.rglob("*.csv")) if raw_dir.exists() else []
    if not files:
        raise FileNotFoundError(DOWNLOAD_HINT.format(path=raw_dir))

    frames = [_read_one(f, max_rows_per_file) for f in files]
    df = pd.concat(frames, ignore_index=True, sort=False)
    log.info("Loaded %d files, %d rows, %d columns", len(files), len(df), df.shape[1])

    if LABEL_COL not in df.columns:
        raise ValueError(f"Expected a 'Label' column; got {list(df.columns)[:8]}...")
    # TrafficLabelling CSVs contain ~290k rows that are only commas (no label, no features).
    # Without this step str(NaN) -> "nan" would become a fake attack class (found via EDA).
    missing_label = df[LABEL_COL].isna() | (df[LABEL_COL].astype(str).str.strip() == "")
    if missing_label.any():
        log.warning("Dropping %d rows with an empty label", int(missing_label.sum()))
        df = df.loc[~missing_label].reset_index(drop=True)
    df[LABEL_COL] = df[LABEL_COL].map(clean_label)
    df[IS_ATTACK_COL] = df[LABEL_COL].str.upper() != "BENIGN"

    if TIME_COL in df.columns:
        df[TIME_COL] = pd.to_datetime(df[TIME_COL], format="mixed", dayfirst=False, errors="coerce")
        df[TIME_COL] = fix_ambiguous_hours(df[TIME_COL])

    # Everything that is not identity/meta should be numeric. Coerce, don't trust.
    skip = set(IDENTITY_COLS) | set(META_COLS)
    for col in df.columns:
        if col not in skip:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df
