"""End-to-end Phase 1 job:  raw CSVs -> clean -> split -> fit features on TRAIN -> save.

Run:  python -m sentinel.data.prepare [--max-rows-per-file 50000]
      python -m sentinel.data.prepare --split-strategy stratified_random \
          --processed-dir data/processed/random
      python -m sentinel.data.prepare --identity-only     (adds the identity files, see below)
Outputs (all git-ignored, reproducible from code + raw data):
  data/processed/{train,val,test}.parquet   model-ready features + label columns
  data/processed/{train,val,test}_identity.parquet
                                            who/when for each row, in the SAME row order:
                                            IPs, ports, timestamp, raw destination port.
                                            Never fed to a model (leakage); used by Phase 4
                                            to group alerts into incidents.
  data/processed/feature_pipeline.joblib    fitted on train only
  data/processed/prepare_report.json        cleaning report, split sizes, class counts
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sentinel.config import Settings, load_settings
from sentinel.data.cleaning import clean_flows, get_feature_columns
from sentinel.data.loader import load_cic_ids2017
from sentinel.data.schema import IDENTITY_COLS, IS_ATTACK_COL, LABEL_COL
from sentinel.data.splitting import split_dataset
from sentinel.features.pipeline import build_feature_pipeline
from sentinel.logging_setup import setup_logging

log = logging.getLogger(__name__)


# Raw (un-scaled) columns kept next to the identity columns. destination_port is also a model
# feature, but after the pipeline it is scaled; correlation needs the real port number.
EXTRA_IDENTITY_COLS = ("destination_port", "protocol")


def identity_frame(part: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in (*IDENTITY_COLS, *EXTRA_IDENTITY_COLS) if c in part.columns]
    return part[cols].reset_index(drop=True)


def _load_clean_split(settings: Settings, max_rows_per_file: int | None):
    raw = load_cic_ids2017(settings.resolve(settings.data.raw_dir), max_rows_per_file)
    clean, report = clean_flows(raw)
    feats = get_feature_columns(clean)
    s = settings.split
    splits = split_dataset(clean, s.strategy, s.train_frac, s.val_frac, s.seed)
    return clean, report, feats, splits


def run(settings: Settings, max_rows_per_file: int | None = None) -> dict:
    _, report, feats, splits = _load_clean_split(settings, max_rows_per_file)
    s = settings.split

    pipe = build_feature_pipeline(settings.features)
    pipe.fit(splits.train[feats])  # <- the ONLY place statistics are learned

    out_dir = settings.resolve(settings.data.processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {"cleaning": report.as_dict(), "split_strategy": s.strategy, "splits": {}}
    for name, part in (("train", splits.train), ("val", splits.val), ("test", splits.test)):
        x = pipe.transform(part[feats])
        meta = part[[LABEL_COL, IS_ATTACK_COL]].reset_index(drop=True)
        pd.concat([x.reset_index(drop=True), meta], axis=1).to_parquet(out_dir / f"{name}.parquet")
        identity_frame(part).to_parquet(out_dir / f"{name}_identity.parquet")
        summary["splits"][name] = {
            "rows": len(part),
            "class_counts": part[LABEL_COL].value_counts().to_dict(),
        }
    joblib.dump(pipe, out_dir / "feature_pipeline.joblib")
    (out_dir / "prepare_report.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info("Wrote processed data to %s", out_dir)
    return summary


def run_identity_only(settings: Settings, max_rows_per_file: int | None = None) -> dict:
    """Write only the *_identity.parquet files for data that was already prepared.

    Loads, cleans and splits again (same code, same seed) but does NOT touch the existing
    feature files or the fitted pipeline, so models trained earlier stay valid. Before writing
    it checks that every row lines up with the existing file (same label in the same position).
    If anything differs it stops: a misaligned identity file would attach the wrong IP to the
    wrong flow.
    """
    _, _, _, splits = _load_clean_split(settings, max_rows_per_file)
    out_dir = settings.resolve(settings.data.processed_dir)
    written: dict = {}
    for name, part in (("train", splits.train), ("val", splits.val), ("test", splits.test)):
        existing_path = out_dir / f"{name}.parquet"
        if not existing_path.exists():
            raise FileNotFoundError(
                f"{existing_path} not found. Run the full job first: "
                "python -m sentinel.data.prepare"
            )
        existing = pd.read_parquet(existing_path, columns=[LABEL_COL])
        if len(existing) != len(part) or not np.array_equal(
            existing[LABEL_COL].to_numpy(), part[LABEL_COL].to_numpy()
        ):
            raise RuntimeError(
                f"The {name} split no longer lines up with {existing_path}. The raw data, config "
                "or code changed since it was prepared. Run the full job instead: "
                "python -m sentinel.data.prepare"
            )
        identity_frame(part).to_parquet(out_dir / f"{name}_identity.parquet")
        written[name] = len(part)
    log.info("Wrote identity files %s to %s", written, out_dir)
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-rows-per-file", type=int, default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split-strategy", choices=["stratified_temporal", "stratified_random"],
                    default=None, help="override the config (used to compare split strategies)")
    ap.add_argument("--processed-dir", default=None,
                    help="write outputs here, e.g. data/processed/random")
    ap.add_argument("--identity-only", action="store_true",
                    help="only write the *_identity.parquet files next to existing prepared data "
                         "(checked row by row against the existing files)")
    args = ap.parse_args()
    setup_logging()
    settings = load_settings(args.config)
    if args.split_strategy:
        settings.split.strategy = args.split_strategy
    if args.processed_dir:
        settings.data.processed_dir = Path(args.processed_dir)
    if args.identity_only:
        run_identity_only(settings, args.max_rows_per_file)
    else:
        run(settings, args.max_rows_per_file)


if __name__ == "__main__":
    main()
