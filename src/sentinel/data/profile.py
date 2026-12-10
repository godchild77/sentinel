"""Dataset profiling used for EDA: facts about the data, computed, never assumed."""
from __future__ import annotations

import numpy as np
import pandas as pd

from sentinel.data.cleaning import get_feature_columns
from sentinel.data.schema import IS_ATTACK_COL, LABEL_COL, SOURCE_FILE_COL, TIME_COL


def profile_flows(df: pd.DataFrame) -> dict:
    feats = get_feature_columns(df)
    x = df[feats]
    counts = df[LABEL_COL].value_counts()
    arr = x.to_numpy(dtype="float64")
    const_cols = [c for c in feats if x[c].nunique(dropna=True) <= 1]
    neg_cols = {c: int((x[c] < 0).sum()) for c in feats if (x[c] < 0).any()}
    out = {
        "n_rows": len(df),
        "n_feature_columns": len(feats),
        "class_counts": counts.to_dict(),
        "class_percent": (100 * counts / counts.sum()).round(4).to_dict(),
        "attack_rate": float(df[IS_ATTACK_COL].mean()),
        "inf_cells": int(np.isinf(arr).sum()),
        "nan_cells": int(np.isnan(arr).sum()),
        "duplicate_rows_features_plus_label": int(df.duplicated(subset=[*feats, LABEL_COL]).sum()),
        "constant_columns": const_cols,
        "columns_with_negative_values": neg_cols,
    }
    if TIME_COL in df.columns:
        ts = df[TIME_COL]
        out["timestamp_unparsed_rows"] = int(ts.isna().sum())
        # CIC timestamps may lack AM/PM. If afternoon hours (13-17) are missing while 1-5 are
        # common, time ordering is unreliable. Look at this before trusting a temporal split.
        out["timestamp_hour_counts"] = {int(h): int(c) for h, c in
                                        ts.dt.hour.value_counts().sort_index().items()}
        if SOURCE_FILE_COL in df.columns:
            rng = df.groupby(SOURCE_FILE_COL)[TIME_COL].agg(["min", "max"])
            out["timestamp_range_by_file"] = {
                f: [str(r["min"]), str(r["max"])] for f, r in rng.iterrows()
            }
    return out
