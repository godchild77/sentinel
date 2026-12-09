"""Dataset profiling used for EDA: facts about the data, computed, never assumed."""
from __future__ import annotations

import numpy as np
import pandas as pd

from sentinel.data.cleaning import get_feature_columns
from sentinel.data.schema import IS_ATTACK_COL, LABEL_COL


def profile_flows(df: pd.DataFrame) -> dict:
    feats = get_feature_columns(df)
    x = df[feats]
    counts = df[LABEL_COL].value_counts()
    arr = x.to_numpy(dtype="float64")
    const_cols = [c for c in feats if x[c].nunique(dropna=True) <= 1]
    neg_cols = {c: int((x[c] < 0).sum()) for c in feats if (x[c] < 0).any()}
    return {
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
