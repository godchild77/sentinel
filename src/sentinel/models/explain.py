"""Explain detector decisions with SHAP (Shapley values).

Intuition: a prediction is a team result. SHAP shares the credit (or blame) for a flow's score
fairly among its features. Start from the BASE value (the average score over the data); each
feature then pushes the score up (toward attack) or down (toward benign); base + all pushes =
the model's output for that flow ("local accuracy").

Shapley value of feature i (F = all features, v(S) = model output using only features in S):
    phi_i = sum over S subset of F\\{i} of  |S|! (|F|-|S|-1)! / |F|!  *  [ v(S + i) - v(S) ]
i.e. the average marginal contribution of i over every order in which features could be added.
Computing this naively is exponential; TreeSHAP does it exactly and fast for tree models.

Units: XGBoost explains in log-odds space; random forest in probability space. Features here
are the PREPARED values (log-compressed then standardised), so a value of +2.3 reads as
"2.3 standard deviations above typical (after log compression)".
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.config import load_settings
from sentinel.logging_setup import setup_logging
from sentinel.models.artifacts import load_bundle
from sentinel.models.train import load_split

log = logging.getLogger(__name__)
SUPPORTED = ("XGBClassifier", "RandomForestClassifier")


@dataclass
class ShapResult:
    values: np.ndarray        # (rows, features): push toward "attack"
    base: np.ndarray          # (rows,): average output before any feature is considered
    feature_names: list[str]
    space: str                # "log-odds" or "probability"

    def reconstructed_output(self) -> np.ndarray:
        """base + sum of pushes; must equal the model output (local accuracy)."""
        return self.base + self.values.sum(axis=1)


def compute_shap(model, X: pd.DataFrame) -> ShapResult:
    import shap  # optional dependency: pip install -e ".[explain]"

    kind = type(model).__name__
    if kind not in SUPPORTED:
        raise ValueError(f"SHAP explanations support {SUPPORTED}, not {kind}")
    explanation = shap.TreeExplainer(model)(X, check_additivity=False)
    values, base = np.asarray(explanation.values), np.asarray(explanation.base_values)
    if values.ndim == 3:                      # random forest: one slice per class
        values, base = values[:, :, 1], base[:, 1] if base.ndim == 2 else base
    if base.ndim == 0:
        base = np.full(len(X), float(base))
    space = "log-odds" if kind == "XGBClassifier" else "probability"
    return ShapResult(values, base, list(X.columns), space)


def additivity_gap(model, X: pd.DataFrame, res: ShapResult) -> float:
    """Sanity check: base + sum(pushes) must reproduce the model output (should be ~0)."""
    if res.space == "log-odds":
        actual = model.predict(X, output_margin=True)
    else:
        actual = model.predict_proba(X)[:, 1]
    return float(np.abs(res.reconstructed_output() - actual).max())


def global_importance(res: ShapResult) -> pd.Series:
    """Mean absolute push per feature: how much each feature moves scores on average."""
    return pd.Series(np.abs(res.values).mean(axis=0), index=res.feature_names).sort_values(
        ascending=False)


def explain_row(res: ShapResult, X: pd.DataFrame, i: int, k: int = 8) -> dict:
    """The k strongest reasons behind row i, in plain structure (also used by the agent later)."""
    order = np.argsort(-np.abs(res.values[i]))[:k]
    reasons = [{
        "feature": res.feature_names[j],
        "value": round(float(X.iloc[i, j]), 3),
        "push": round(float(res.values[i, j]), 4),
        "direction": "toward attack" if res.values[i, j] > 0 else "toward benign",
    } for j in order]
    return {"base": round(float(res.base[i]), 4),
            "output": round(float(res.reconstructed_output()[i]), 4),
            "space": res.space, "top_reasons": reasons}


def pick_examples(y: np.ndarray, score: np.ndarray, thr: float) -> dict[str, int | None]:
    """One confident hit, the worst false alarm, the worst miss (indices into the sample)."""
    def best(mask, largest):
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            return None
        return int(idx[np.argmax(score[idx]) if largest else np.argmin(score[idx])])

    flagged = score >= thr
    return {
        "true_positive": best((y == 1) & flagged, True),
        "false_positive": best((y == 0) & flagged, True),
        "false_negative": best((y == 1) & ~flagged, False),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="SHAP explanations for a saved model")
    ap.add_argument("--model-path", default="models/xgboost.joblib")
    ap.add_argument("--processed-dir", default=None)
    ap.add_argument("--n-rows", type=int, default=3000, help="validation rows to explain")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    setup_logging()

    st = load_settings()
    pdir = Path(args.processed_dir) if args.processed_dir else st.resolve(st.data.processed_dir)
    bundle = load_bundle(args.model_path)
    drop = tuple(bundle.metadata.get("dropped_features", ()))
    X, y, labels = load_split(pdir / "val.parquet", drop)
    rng = np.random.default_rng(args.seed)
    idx = np.sort(rng.choice(len(X), size=min(args.n_rows, len(X)), replace=False))
    X, y, labels = X.iloc[idx][bundle.feature_names], y[idx], labels[idx]

    score = bundle.score(X)
    res = compute_shap(bundle.model, X)
    imp = global_importance(res)
    gap = additivity_gap(bundle.model, X, res)

    print(f"\nGlobal importance (mean |SHAP|, {res.space} units), top {args.top}:")
    print(imp.head(args.top).round(4).to_string())
    examples = {}
    for kind, i in pick_examples(y, score, bundle.threshold).items():
        if i is None:
            continue
        e = explain_row(res, X, i)
        e.update({"true_label": str(labels[i]), "score": round(float(score[i]), 4)})
        examples[kind] = e
        print(f"\n[{kind}] true label: {labels[i]}  score: {score[i]:.3f}  "
              f"(threshold {bundle.threshold:.3f})")
        for r in e["top_reasons"]:
            print(f"   {r['feature']:<32} value {r['value']:>7}  push {r['push']:>8}  "
                  f"{r['direction']}")

    out = st.resolve(Path("reports")) / f"explain_{bundle.name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"model": bundle.name, "n_rows": len(X), "space": res.space,
                               "global_importance": imp.head(30).round(5).to_dict(),
                               "examples": examples, "max_additivity_gap": gap}, indent=2))
    log.info("Saved %s", out)


if __name__ == "__main__":
    main()
