"""Leakage-aware train/val/test splitting.

Two strategies, deliberately both available so Phase 2 can show how much a random split
flatters the model:

* stratified_random   - shuffle within each class. Optimistic: near-identical flows from the
                        same attack burst land on both sides.
* stratified_temporal - within each class, sort by time; earliest -> train, latest -> test.
                        Closer to deployment ("train on the past, predict the future") while
                        still guaranteeing every class appears in every split.

Splitting happens BEFORE any statistic (mean, scaler, imputer) is fitted.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sentinel.data.schema import LABEL_COL, TIME_COL

log = logging.getLogger(__name__)


@dataclass
class Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def sizes(self) -> dict[str, int]:
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}


def split_dataset(
    df: pd.DataFrame,
    strategy: str = "stratified_temporal",
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> Splits:
    if not (0 < train_frac and 0 < val_frac and train_frac + val_frac < 1):
        raise ValueError("train_frac + val_frac must be < 1")
    if strategy == "stratified_temporal" and TIME_COL not in df.columns:
        log.warning("No %s column; falling back to stratified_random", TIME_COL)
        strategy = "stratified_random"
    if strategy not in {"stratified_temporal", "stratified_random"}:
        raise ValueError(f"Unknown split strategy: {strategy}")

    rng = np.random.default_rng(seed)
    parts: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}

    for label, grp in df.groupby(LABEL_COL, sort=True):
        if strategy == "stratified_temporal":
            idx = grp.sort_values(TIME_COL, kind="stable").index.to_numpy()
        else:
            idx = rng.permutation(grp.index.to_numpy())

        n = len(idx)
        if n < 3:
            log.warning("Class %r has %d rows: all assigned to train", label, n)
            parts["train"].append(idx)
            continue
        n_train = max(1, int(round(n * train_frac)))
        n_val = max(1, int(round(n * val_frac)))
        n_train = min(n_train, n - 2)  # keep at least 1 val + 1 test
        n_val = min(n_val, n - n_train - 1)
        parts["train"].append(idx[:n_train])
        parts["val"].append(idx[n_train : n_train + n_val])
        parts["test"].append(idx[n_train + n_val :])

    def take(key: str) -> pd.DataFrame:
        ids = np.concatenate(parts[key]) if parts[key] else np.array([], dtype=int)
        return df.loc[ids].sort_index()

    splits = Splits(take("train"), take("val"), take("test"))
    log.info("Split sizes (%s): %s", strategy, splits.sizes())
    return splits
