"""End-to-end Phase 1 job:  raw CSVs -> clean -> split -> fit features on TRAIN -> save.

Run:  python -m sentinel.data.prepare [--max-rows-per-file 50000]
      python -m sentinel.data.prepare --split-strategy stratified_random \
          --processed-dir data/processed/random
Outputs (all git-ignored, reproducible from code + raw data):
  data/processed/{train,val,test}.parquet   model-ready features + label columns
  data/processed/feature_pipeline.joblib    fitted on train only
  data/processed/prepare_report.json        cleaning report, split sizes, class counts
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import pandas as pd

from sentinel.config import Settings, load_settings
from sentinel.data.cleaning import clean_flows, get_feature_columns
from sentinel.data.loader import load_cic_ids2017
from sentinel.data.schema import IS_ATTACK_COL, LABEL_COL
from sentinel.data.splitting import split_dataset
from sentinel.features.pipeline import build_feature_pipeline
from sentinel.logging_setup import setup_logging

log = logging.getLogger(__name__)


def run(settings: Settings, max_rows_per_file: int | None = None) -> dict:
    raw = load_cic_ids2017(settings.resolve(settings.data.raw_dir), max_rows_per_file)
    clean, report = clean_flows(raw)
    feats = get_feature_columns(clean)

    s = settings.split
    splits = split_dataset(clean, s.strategy, s.train_frac, s.val_frac, s.seed)

    pipe = build_feature_pipeline(settings.features)
    pipe.fit(splits.train[feats])  # <- the ONLY place statistics are learned

    out_dir = settings.resolve(settings.data.processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {"cleaning": report.as_dict(), "split_strategy": s.strategy, "splits": {}}
    for name, part in (("train", splits.train), ("val", splits.val), ("test", splits.test)):
        x = pipe.transform(part[feats])
        meta = part[[LABEL_COL, IS_ATTACK_COL]].reset_index(drop=True)
        pd.concat([x.reset_index(drop=True), meta], axis=1).to_parquet(out_dir / f"{name}.parquet")
        summary["splits"][name] = {
            "rows": len(part),
            "class_counts": part[LABEL_COL].value_counts().to_dict(),
        }
    joblib.dump(pipe, out_dir / "feature_pipeline.joblib")
    (out_dir / "prepare_report.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info("Wrote processed data to %s", out_dir)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-rows-per-file", type=int, default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split-strategy", choices=["stratified_temporal", "stratified_random"],
                    default=None, help="override the config (used to compare split strategies)")
    ap.add_argument("--processed-dir", default=None,
                    help="write outputs here, e.g. data/processed/random")
    args = ap.parse_args()
    setup_logging()
    settings = load_settings(args.config)
    if args.split_strategy:
        settings.split.strategy = args.split_strategy
    if args.processed_dir:
        settings.data.processed_dir = Path(args.processed_dir)
    run(settings, args.max_rows_per_file)


if __name__ == "__main__":
    main()
