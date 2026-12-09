"""Cleaning with an audit trail: every dropped row is counted and reported."""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from sentinel.data.schema import IDENTITY_COLS, LABEL_COL, META_COLS

log = logging.getLogger(__name__)


def get_feature_columns(df: pd.DataFrame, exclude: tuple[str, ...] = ()) -> list[str]:
    """Numeric model inputs = numeric columns minus identity, meta and explicit exclusions."""
    skip = set(IDENTITY_COLS) | set(META_COLS) | set(exclude)
    return [c for c in df.select_dtypes(include=[np.number]).columns if c not in skip]


@dataclass
class CleaningReport:
    rows_in: int
    inf_cells_replaced: int
    rows_dropped_nan: int
    rows_dropped_duplicate: int
    rows_out: int

    def as_dict(self) -> dict:
        return asdict(self)


def clean_flows(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Replace +/-inf with NaN, drop rows with NaN features, drop duplicate flows.

    Duplicates are defined on features + label (NOT on timestamp/IP): two flows with
    identical behaviour are the same training example. Removing them BEFORE splitting
    prevents the same example landing in both train and test (a classic leakage path).
    """
    feats = get_feature_columns(df)
    rows_in = len(df)

    block = df[feats]
    inf_mask = np.isinf(block.to_numpy(dtype="float64"))
    inf_cells = int(inf_mask.sum())
    df = df.copy()
    df[feats] = block.replace([np.inf, -np.inf], np.nan)

    before = len(df)
    df = df.dropna(subset=feats)
    dropped_nan = before - len(df)

    before = len(df)
    df = df.drop_duplicates(subset=[*feats, LABEL_COL])
    dropped_dup = before - len(df)

    report = CleaningReport(rows_in, inf_cells, dropped_nan, dropped_dup, len(df))
    log.info("Cleaning: %s", report)
    return df.reset_index(drop=True), report
