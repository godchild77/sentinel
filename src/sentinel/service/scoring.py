"""Scoring service: raw flow features in, attack score out.

Two entry points because data arrives in two shapes:
  score_raw       raw flow features (what a sensor sends). We apply the SAME fitted feature
                  pipeline that training used, then the model. This is what the API uses.
  score_features  rows that are already transformed (the prepared parquet files). Used by the
                  replay job.
Keeping the pipeline inside the service is the defence against train/serve skew.
"""
from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sentinel.data.schema import canonical_name
from sentinel.models.artifacts import ModelBundle, load_bundle

log = logging.getLogger(__name__)


class MissingFeaturesError(ValueError):
    pass


class Scorer:
    def __init__(self, bundle: ModelBundle, pipeline=None):
        self.bundle = bundle
        self.pipeline = pipeline

    @classmethod
    def load(cls, model_path: Path | str, pipeline_path: Path | str | None = None) -> Scorer:
        bundle = load_bundle(model_path)
        pipeline = None
        if pipeline_path is not None and Path(pipeline_path).exists():
            pipeline = joblib.load(pipeline_path)
        elif pipeline_path is not None:
            log.warning("No feature pipeline at %s: only pre-transformed rows can be scored",
                        pipeline_path)
        return cls(bundle, pipeline)

    @property
    def name(self) -> str:
        return self.bundle.name

    @property
    def threshold(self) -> float:
        return float(self.bundle.threshold)

    def raw_columns(self) -> list[str]:
        if self.pipeline is None:
            raise RuntimeError("Scorer has no feature pipeline")
        first = self.pipeline.steps[0][1]
        # our FlowFeatureEngineer records the raw columns it was fitted on (input_columns_);
        # the fallback covers pipelines that follow scikit-learn's usual attribute.
        cols = getattr(first, "input_columns_", None)
        if cols is None:
            cols = self.pipeline.feature_names_in_
        return list(cols)

    def score_features(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.bundle.score(X), dtype=float)

    def score_raw(self, raw: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError(
                "No feature pipeline loaded. Run: python -m sentinel.data.prepare "
                "(it writes data/processed/feature_pipeline.joblib)"
            )
        raw = raw.rename(columns=canonical_name)
        need = self.raw_columns()
        missing = [c for c in need if c not in raw.columns]
        if missing:
            shown = ", ".join(missing[:10]) + (" ..." if len(missing) > 10 else "")
            raise MissingFeaturesError(f"{len(missing)} required feature(s) missing: {shown}")
        x = self.pipeline.transform(raw[need])
        return self.score_features(x)

    def is_alert(self, scores: np.ndarray) -> np.ndarray:
        return np.asarray(scores) >= self.threshold
