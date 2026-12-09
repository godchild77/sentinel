"""Feature pipeline: ONE sklearn Pipeline object used for training AND serving.

Fit on the training split only. Persisting the fitted pipeline guarantees that the API
(Phase 4) transforms events exactly as training did - the main defence against
train/serve skew.

Steps:
  1. FlowFeatureEngineer  - ratios such as bytes-per-packet (safe division)
  2. InfToNan + median imputer - at serving time we cannot drop a bad row, so we impute
                            (training already dropped them in cleaning, see ARCHITECTURE D-003)
  3. VarianceThreshold    - drop columns constant in TRAIN
  4. SignedLog1p          - flow features are heavy-tailed (bytes span 0..1e9); compress them
  5. StandardScaler       - zero mean, unit variance (needed by LogReg / autoencoder)
Tree models do not need steps 4-5 but are unaffected by them, so we keep one pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sentinel.config import FeatureConfig


def _safe_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    """num/den, defined as 0 where den == 0 (no inf, no NaN)."""
    out = num / den.where(den != 0)
    return out.fillna(0.0)


class FlowFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless: adds a few behavioural ratios when their source columns exist."""

    _DERIVED = {
        "fwd_bytes_per_packet": ("total_length_of_fwd_packets", "total_fwd_packets"),
        "bwd_bytes_per_packet": ("total_length_of_bwd_packets", "total_backward_packets"),
        "fwd_bwd_packet_ratio": ("total_fwd_packets", "total_backward_packets"),
        "fwd_bwd_byte_ratio": ("total_length_of_fwd_packets", "total_length_of_bwd_packets"),
    }

    def fit(self, X: pd.DataFrame, y=None):
        self.input_columns_ = list(X.columns)
        self.derived_ = [
            name for name, (a, b) in self._DERIVED.items() if a in X.columns and b in X.columns
        ]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for name in self.derived_:
            a, b = self._DERIVED[name]
            X[name] = _safe_ratio(X[a], X[b])
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array([*self.input_columns_, *self.derived_], dtype=object)


class InfToNan(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(getattr(X, "columns", range(X.shape[1])), dtype=object)
        return self

    def transform(self, X):
        return pd.DataFrame(X).replace([np.inf, -np.inf], np.nan).set_axis(
            getattr(X, "columns", None) if hasattr(X, "columns") else range(X.shape[1]), axis=1
        )


class SignedLog1p(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    """sign(x) * log(1 + |x|): log compression that survives the negatives present in CIC data."""

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(getattr(X, "columns", range(X.shape[1])), dtype=object)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype="float64")
        return np.sign(arr) * np.log1p(np.abs(arr))


def build_feature_pipeline(cfg: FeatureConfig | None = None) -> Pipeline:
    cfg = cfg or FeatureConfig()
    steps: list[tuple[str, object]] = [
        ("engineer", FlowFeatureEngineer()),
        ("inf_to_nan", InfToNan()),
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
    ]
    if cfg.drop_constant:
        steps.append(("drop_constant", VarianceThreshold(0.0)))
    if cfg.log_transform:
        steps.append(("log", SignedLog1p()))
    steps.append(("scale", StandardScaler()))
    return Pipeline(steps).set_output(transform="pandas")
