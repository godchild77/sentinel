"""Typed configuration: YAML file + environment override.

Why pydantic: a typo in config.yaml fails at startup with a clear message,
not 40 minutes into a training run.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


class DataConfig(BaseModel):
    raw_dir: Path = Path("data/raw/cic-ids2017")
    processed_dir: Path = Path("data/processed")
    benign_label: str = "BENIGN"


class SplitConfig(BaseModel):
    strategy: str = Field(
        "stratified_temporal", pattern="^(stratified_temporal|stratified_random)$"
    )
    train_frac: float = Field(0.70, gt=0, lt=1)
    val_frac: float = Field(0.15, gt=0, lt=1)
    seed: int = 42

    @model_validator(mode="after")
    def _fractions_leave_room_for_test(self) -> SplitConfig:
        if self.train_frac + self.val_frac >= 1:
            raise ValueError("train_frac + val_frac must be < 1 (the rest is the test set)")
        return self


class FeatureConfig(BaseModel):
    log_transform: bool = True
    drop_constant: bool = True


class Settings(BaseModel):
    data: DataConfig = DataConfig()
    split: SplitConfig = SplitConfig()
    features: FeatureConfig = FeatureConfig()

    def resolve(self, p: Path) -> Path:
        """Relative paths are relative to the project root."""
        return p if p.is_absolute() else PROJECT_ROOT / p


def load_settings(path: Path | None = None) -> Settings:
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    raw = yaml.safe_load(cfg_path.read_text()) if cfg_path.exists() else {}
    settings = Settings(**(raw or {}))
    if env_dir := os.environ.get("SENTINEL_DATA_DIR"):
        settings.data.raw_dir = Path(env_dir)
    return settings
