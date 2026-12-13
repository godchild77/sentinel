"""Save / load a trained detector together with everything needed to use it later.

Why a bundle and not just the model? The API (Phase 4) must know three more things:
  * the exact feature names and ORDER the model was trained on,
  * the decision threshold chosen on validation,
  * how it was trained (for audit and for spotting stale models).
Training code and inference code stay separate: training writes a bundle, inference reads it.
"""
from __future__ import annotations

import logging
import platform
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import joblib
import sklearn

log = logging.getLogger(__name__)


@dataclass
class ModelBundle:
    name: str
    model: object
    feature_names: list[str]
    threshold: float
    metadata: dict = field(default_factory=dict)

    def score(self, X):
        """Attack score in [0, 1] for a DataFrame with the training columns."""
        return self.model.predict_proba(X[self.feature_names])[:, 1]

    def predict(self, X):
        return (self.score(X) >= self.threshold).astype(int)


def _versions() -> dict:
    out = {"python": platform.python_version(), "sklearn": sklearn.__version__}
    try:
        import xgboost

        out["xgboost"] = xgboost.__version__
    except ImportError:  # optional
        pass
    return out


def save_bundle(bundle: ModelBundle, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle.metadata = {
        **bundle.metadata,
        "saved_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "versions": _versions(),
    }
    joblib.dump(bundle, path)
    log.info("Saved model bundle %s (threshold %.4f)", path, bundle.threshold)
    return path


def load_bundle(path: Path | str) -> ModelBundle:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Train and save it first, e.g.\n"
            "  python -m sentinel.models.train --models xgboost --save-model"
        )
    bundle = joblib.load(path)
    if not isinstance(bundle, ModelBundle):
        raise TypeError(f"{path} does not contain a ModelBundle")
    saved = bundle.metadata.get("versions", {}).get("sklearn")
    if saved and saved != sklearn.__version__:
        log.warning("Model saved with scikit-learn %s but %s is installed; results may differ",
                    saved, sklearn.__version__)
    return bundle
