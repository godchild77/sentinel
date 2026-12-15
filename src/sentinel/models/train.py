"""Train baseline detectors and evaluate them with the correct protocol.

    python -m sentinel.models.train --models dummy logreg random_forest xgboost
    python -m sentinel.models.train --models xgboost --drop-features destination_port
    python -m sentinel.models.train --models xgboost --evaluate-test      # once, at the end

Protocol (this is what interviewers want to hear):
  1. Fit on TRAIN.
  2. Choose the decision threshold on VALIDATION.
  3. Touch TEST once, with that fixed threshold, only when --evaluate-test is given.
Every run writes a JSON file under reports/runs/ so results are reproducible and citable
in EXPERIMENTS.md. Nothing here is hard-coded: numbers come only from your data.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from sentinel.config import load_settings
from sentinel.data.schema import IS_ATTACK_COL, LABEL_COL
from sentinel.logging_setup import setup_logging
from sentinel.models.artifacts import ModelBundle, save_bundle
from sentinel.models.baselines import MODEL_NAMES, make_model
from sentinel.models.evaluation import (
    best_threshold_for_f1,
    calibration_table,
    compute_binary_metrics,
    per_class_detection_rate,
    threshold_for_fpr,
    threshold_for_min_precision,
)

log = logging.getLogger(__name__)


def load_split(path: Path, drop_features: tuple[str, ...] = ()):
    df = pd.read_parquet(path)
    y = df[IS_ATTACK_COL].astype(int).to_numpy()
    labels = df[LABEL_COL].to_numpy()
    X = df.drop(columns=[LABEL_COL, IS_ATTACK_COL, *drop_features])
    return X, y, labels


def stratified_subsample(X, y, labels, n: int, seed: int):
    """Keep class proportions (by detailed label) while shrinking train for fast iteration."""
    if n <= 0 or n >= len(X):
        return X, y, labels
    idx, _ = train_test_split(
        np.arange(len(X)), train_size=n, stratify=labels, random_state=seed
    )
    return X.iloc[idx], y[idx], labels[idx]


def top_features(model, columns, k: int = 10) -> dict[str, float] | None:
    imp = getattr(model, "feature_importances_", None)
    if imp is None:
        return None
    order = np.argsort(imp)[::-1][:k]
    return {columns[i]: round(float(imp[i]), 4) for i in order}


def fit_and_score(name, Xtr, ytr, Xva, yva, lva, Xte=None, yte=None, lte=None, seed=42,
                  model_params=None, fpr_target=None):
    """Returns (result_dict, fitted_model, best_f1_threshold)."""
    model = make_model(name, ytr, seed, **(model_params or {}))
    t0 = time.time()
    model.fit(Xtr, ytr)
    fit_s = time.time() - t0

    s_val = model.predict_proba(Xva)[:, 1]
    thr_f1, _ = best_threshold_for_f1(yva, s_val)
    thr_p90 = threshold_for_min_precision(yva, s_val, 0.90)

    result: dict = {
        "model": name,
        "fit_seconds": round(fit_s, 1),
        "val_at_0.5": compute_binary_metrics(yva, s_val, 0.5),
        "val_at_best_f1": compute_binary_metrics(yva, s_val, thr_f1),
        "val_at_precision_0.90": (
            compute_binary_metrics(yva, s_val, thr_p90) if thr_p90 is not None else None
        ),
        "val_per_class": per_class_detection_rate(lva, s_val >= thr_f1).round(4).to_dict("index"),
        "top_features": top_features(model, list(Xtr.columns)),
        "val_calibration": calibration_table(yva, s_val).round(4).to_dict("records"),
    }
    if fpr_target is not None:  # same false-alarm rate for every model: a fair comparison
        thr_fpr = threshold_for_fpr(yva, s_val, fpr_target)
        result["val_at_fpr_target"] = {"fpr_target": fpr_target, "threshold": thr_fpr,
                                        **compute_binary_metrics(yva, s_val, thr_fpr)}
        result["val_per_class_at_fpr"] = (
            per_class_detection_rate(lva, s_val >= thr_fpr).round(4).to_dict("index")
        )
    if hasattr(model, "history_"):
        result["training_history"] = model.history_
    if Xte is not None:  # test touched once, threshold frozen from validation
        s_test = model.predict_proba(Xte)[:, 1]
        result["test_at_val_best_f1_threshold"] = compute_binary_metrics(yte, s_test, thr_f1)
        result["test_per_class"] = (
            per_class_detection_rate(lte, s_test >= thr_f1).round(4).to_dict("index")
        )
    return result, model, thr_f1


def run_model(*args, **kwargs) -> dict:
    """Result dict only (kept for tests and notebooks)."""
    return fit_and_score(*args, **kwargs)[0]


def print_table(results: list[dict], key: str) -> None:
    cols = ["precision", "recall", "f1", "pr_auc", "roc_auc", "accuracy",
            "false_positive_rate", "brier"]
    heads = ["precision", "recall", "f1", "pr_auc", "roc_auc", "accuracy", "fpr", "brier"]
    if not any(r.get(key) for r in results):
        return
    print(f"\n{key}")
    print(f"{'model':<14}" + "".join(f"{h:>11}" for h in heads))
    for r in results:
        m = r.get(key)
        if m:
            print(f"{r['model']:<14}" + "".join(f"{m[c]:>11.4f}" for c in cols))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["dummy", "logreg"], choices=MODEL_NAMES)
    ap.add_argument("--max-train-rows", type=int, default=300_000,
                    help="stratified subsample of train for speed; 0 = use all")
    ap.add_argument("--drop-features", nargs="*", default=[],
                    help="ablation, e.g. destination_port")
    ap.add_argument("--show-per-class", action="store_true",
                    help="print the share of each true class flagged at the best-F1 threshold")
    ap.add_argument("--calibration", action="store_true",
                    help="print predicted-vs-observed attack rate per score bin (validation)")
    ap.add_argument("--save-model", action="store_true",
                    help="save each trained model + threshold + feature names under --model-dir")
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--evaluate-test", action="store_true", help="also score the TEST split (once)")
    ap.add_argument("--per-class-at-fpr", type=float, default=None, metavar="RATE",
                    help="also print per-class recall when each model is set to flag about RATE "
                         "of benign flows (e.g. 0.01): compares models at equal false alarms")
    ap.add_argument("--ae-epochs", type=int, default=None,
                    help="autoencoder only: maximum training epochs (default 30)")
    ap.add_argument("--processed-dir", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    setup_logging()

    st = load_settings()
    pdir = Path(args.processed_dir) if args.processed_dir else st.resolve(st.data.processed_dir)
    drop = tuple(args.drop_features)

    Xtr, ytr, ltr = load_split(pdir / "train.parquet", drop)
    Xtr, ytr, ltr = stratified_subsample(Xtr, ytr, ltr, args.max_train_rows, args.seed)
    Xva, yva, lva = load_split(pdir / "val.parquet", drop)
    test = load_split(pdir / "test.parquet", drop) if args.evaluate_test else (None, None, None)
    log.info("train=%d  val=%d  attack rate train=%.3f", len(Xtr), len(Xva), ytr.mean())

    results = []
    for name in args.models:
        log.info("Training %s ...", name)
        params = {"epochs": args.ae_epochs} \
            if name.startswith("autoencoder") and args.ae_epochs else None
        result, model, thr = fit_and_score(name, Xtr, ytr, Xva, yva, lva, *test, seed=args.seed,
                                           model_params=params, fpr_target=args.per_class_at_fpr)
        results.append(result)
        if args.save_model:
            meta = {"n_train": len(Xtr), "dropped_features": list(drop),
                    "val_at_best_f1": result["val_at_best_f1"], "processed_dir": str(pdir)}
            save_bundle(ModelBundle(name, model, list(Xtr.columns), thr, meta),
                        Path(args.model_dir) / f"{name}.joblib")

    print_table(results, "val_at_0.5")
    print_table(results, "val_at_best_f1")
    print_table(results, "val_at_precision_0.90")
    print_table(results, "test_at_val_best_f1_threshold")
    if args.calibration:
        for r in results:
            print(f"\nCalibration, validation ({r['model']}): predicted vs observed attack rate")
            print(pd.DataFrame(r["val_calibration"]).to_string(index=False))
    if args.show_per_class:
        for r in results:
            print(f"\nPer-class flagged rate, validation ({r['model']}): "
                  "BENIGN = false-alarm rate, attacks = recall")
            print(pd.DataFrame(r["val_per_class"]).T.to_string())
    if args.per_class_at_fpr:
        for r in results:
            m = r["val_at_fpr_target"]
            print(f"\nAt a fixed false-alarm rate of about {args.per_class_at_fpr:.2%} "
                  f"({r['model']}): precision {m['precision']:.4f}  recall {m['recall']:.4f}  "
                  f"f1 {m['f1']:.4f}  actual fpr {m['false_positive_rate']:.4f}")
            print(pd.DataFrame(r["val_per_class_at_fpr"]).T.to_string())
    for r in results:
        if r["top_features"]:
            print(f"\nTop features ({r['model']}): {r['top_features']}")

    out = Path(st.resolve(Path("reports"))) / "runs"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    payload = {"args": vars(args), "n_train": len(Xtr), "n_val": len(Xva), "results": results}
    (out / f"run_{stamp}.json").write_text(json.dumps(payload, indent=2, default=str))
    log.info("Saved reports/runs/run_%s.json", stamp)


if __name__ == "__main__":
    main()
