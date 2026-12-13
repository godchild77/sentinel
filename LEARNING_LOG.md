# Learning Log

## Session 1 — Project setup and data engineering (Phase 1)
**Built:** repo + src layout, typed config, loader, cleaning with audit report, leakage-aware
splitting, one sklearn feature pipeline, prepare job, 17 tests (synthetic data).

**Concepts:** reproducible project structure; data leakage (duplicates, fitting on all data,
random vs temporal split); train/serve skew; why accuracy is useless on imbalanced data (Phase 2 next).

**Decisions:** see ARCHITECTURE.md D-001..D-007.

**Understanding so far:** not yet assessed (knowledge check pending).

**Revise:** leakage paths; why the scaler is fit on train only; random vs temporal split.

**Next:** run on real data, fill EXPERIMENTS.md, then Phase 2 baselines.

## Session 2 — Real data run, bug found, Phase 2A (metrics + baselines)
**Found:** EDA showed a fake "nan" class (288,602 blank rows) counted as attacks. Cleaning had
silently dropped them, so processed data was fine, but the EDA numbers and loader were wrong.
Lesson: read the profile, do not trust "it ran".
**Built:** `models/evaluation.py` (precision, recall, F1, ROC-AUC, PR-AUC, threshold choice,
per-class detection), `models/baselines.py` (dummy, logreg, random forest, xgboost),
`models/train.py` (train -> validation threshold -> test once). 29 tests, including metrics
checked against hand calculations.
**Concepts:** accuracy trap; confusion matrix; precision/recall trade-off; ROC-AUC vs PR-AUC;
choosing a threshold on validation; class weights; base-rate effect on false alarms.
**Understanding so far:** not yet assessed (knowledge check pending).
**Revise:** why PR-AUC over ROC-AUC when positives are rare; why threshold is chosen on validation.
**Next:** run baselines on real data, read results honestly, destination_port ablation, then
Isolation Forest, SHAP and threshold/calibration work (Phase 2B).

**Session 2b — second data bug found by EDA:** timestamps use a 12-hour clock without AM/PM, so
afternoon flows looked like 1-5 AM and the temporal split ordered time wrongly. Fixed with a
documented heuristic and tests. Lesson: validate assumptions about the data with a profile
(hour histogram) before trusting a split built on it.

**Session 2c — first real results (validation):** random forest and XGBoost reach F1 ~0.986 once the
threshold is tuned; logreg is much weaker (F1 ~0.77); dummy shows accuracy 0.83 with zero recall.
Learned: threshold tuning on validation, why XGBoost at 0.5 over-alarms, why accuracy misleads.
Revise: precision vs recall in plain words; ROC-AUC vs PR-AUC; why test is touched once.
Next: ablations (destination_port, top-2 packet-size features), test run, Isolation Forest, SHAP.

## Session 3 — Phase 2B start: anomaly detection
**Built:** Isolation Forest detector (benign-only and all-data modes), per-class output,
split-strategy override in `prepare`, 39 tests.
**Concepts:** supervised vs unsupervised; path length and score s = 2^(-E[h]/c(n)); why floods are hard
for anomaly detectors.
**Understanding so far:** not yet assessed. **Next:** run EXP-003..005, then SHAP and the single test run.

## Session 4 — Phase 2B continued: explainability and model artifacts
**Built:** `ModelBundle` save/load, calibration table + Brier score, SHAP module (global importance and
per-flow reasons for a true positive, a false positive and a false negative), 47 tests.
**Concepts:** Shapley values (fair credit sharing, base + pushes = output), TreeSHAP, log-odds vs probability
units, calibration, why training and inference code are separated.
**Understanding so far:** not yet assessed. **Revise:** the 2-feature Shapley hand example; calibration vs ranking.

## Session 5 — Phase 2B results (real data)
**Ran:** Isolation Forest (2 modes), two ablations, random-vs-temporal split, calibration, SHAP on both tree models.
**Learned:** unsupervised detection finds floods but misses scans and brute force; the random split flatters models
(about 3.7x fewer errors); XGBoost scores are not probabilities (threshold 0.9858); SHAP and built-in importance can
disagree; importance does not mean necessity (dropping top features changed little).
**Revise:** why benign-only beats fit-on-everything for Isolation Forest; calibration table reading; SHAP additivity.
**Next:** one more ablation (init_win_bytes + destination_port), then the single test run.

## Session 6 — Phase 2 finished (real data)
**Ran:** the 3-feature ablation and the single test-set run.
**Learned:** dropping the top SHAP features cost at most 0.0027 F1, so no shortcut dependence found. On the test set the ranking was excellent (PR-AUC 0.998-0.9996) but recall fell (RF 0.967, XGBoost 0.917) because the threshold from validation was too strict for the later time period. A threshold is not a permanent constant.
**Revise:** difference between ranking quality (AUC) and a fixed threshold; why the test set may be used only once.
**Next:** Phase 3, the PyTorch autoencoder.

