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

## Session 7 — Phase 3 started: the autoencoder
**Concept:** a neural network with a narrow middle (8 numbers) is trained to rebuild its own input. Trained on normal traffic only, it rebuilds normal flows well and unusual flows badly; the rebuild error (mean squared difference) is the anomaly score.
**Vocabulary:** encoder (squeezes), bottleneck / code (the 8 numbers), decoder (rebuilds), epoch (one pass over the data), batch (rows per update), loss (error being minimised), Adam (the update rule), early stopping (stop when a held-out score stops improving), holdout (benign rows set aside from train).
**Built:** `autoencoder.py`, `autoencoder_benign` / `autoencoder_all`, 11 tests (all synthetic), save and load.
**Not done yet:** the real run (EXP-010). Do not quote any autoencoder result until it exists.

## Session 8 — Phase 3 first real run (EXP-010)
**Learned:** autoencoder (benign-only) PR-AUC 0.81 vs Isolation Forest 0.55, with 1% instead of 9.4% false alarms; it catches PortScan but misses much of what Isolation Forest catches (DDoS, Bot, slow DoS), though at different false-alarm rates. Training on all rows destroys it (ROC-AUC 0.53). Loss was still falling at epoch 30.
**Idea to remember:** compare detectors at the SAME false-alarm rate; otherwise the one that alarms more looks better.
**Added code:** `--per-class-at-fpr`, `--ae-epochs`, `threshold_for_fpr`, training history saved in run JSON.
**Next:** EXP-011.

## Session 9 — Phase 3 finished (EXP-011)
**Learned:** at equal false alarms (1%) the autoencoder caught 61% of attacks and Isolation Forest only 1.7%. My earlier reading ("different attacks, complementary") came from comparing detectors with different false-alarm rates and was wrong. Training longer lowered the reconstruction error but made detection worse (PR-AUC 0.81 to 0.78).
**Mistake worth remembering:** unequal operating points can flip a conclusion. Always fix the false-alarm rate (or compare PR curves) before comparing detectors.
**Revise:** why low reconstruction loss does not mean a good detector; why autoencoder_all fails.
**Next:** Phase 4 (FastAPI, PostgreSQL, incident correlation).

## Session 10 — Phase 4 built
**Concepts:** a scoring service (same saved pipeline as training), a database for alerts and incidents, incident correlation (group alerts by source IP and time gap), an API with validation and an optional key.
**Built:** `service/` (scoring, db, correlation, replay), `api/main.py`, identity files with an alignment check, 23 new tests (81 in total), Postgres compose file.
**Bug found while testing:** a request containing NaN made FastAPI's own error reply fail to encode (a 500 instead of a 422). Fixed with a custom validation-error handler that also stops echoing the input back.
**Honest status:** nothing about grouping quality is known yet; it needs the real replay (EXP-012).

## Session 11 — Phase 4 replay on real data (EXP-012)
**Learned:** the whole system reproduced the offline detector numbers (precision 0.9831, recall 0.9910). 64,376 alerts became 66 incidents. Small incidents were mostly false alarms; most false alarms were hidden inside port-scan incidents; the compression ratio is inflated by the benchmark.
**Habit:** a share printed as 1.000 can be rounded (about 24 benign alerts were inside "pure" incidents); check totals by subtraction.
**Next:** Phase 5, the RAG layer.

## Session 12 — Phase 4b: campaigns
**Concept:** an incident groups alerts from ONE source; a campaign links related incidents from DIFFERENT sources. Two rules: shared target at overlapping times, and reverse direction (A talks to B while B talks to A).
**Algorithm:** union-find (disjoint sets): every link merges two groups; following parents finds which group an incident belongs to. Makes links transitive cheaply.
**Engineering:** old databases are upgraded by adding the new nullable column; 9 new tests (90 total), one shaped like the real Bot case.
**Honest note:** I designed the rules after seeing the Bot case, so it working there proves little. The real test is how many benign incidents get wrongly linked (EXP-013).
**Result (EXP-013):** 9 campaigns from 25 incidents. The Bot activity became one campaign (expected by design). 7 of 9 campaigns were pure false alarms, but tiny (23 alerts across six of them). Lesson: a linking rule that helps on one case creates noise elsewhere; measure both.

## Session 13 — Phase 5: retrieval (RAG without the generation yet)
**Concepts:** RAG = Retrieval-Augmented Generation: find relevant text first, then let a language model answer using it (Phase 6). Embedding = text turned into a vector so similar meaning means nearby vectors. TF-IDF = keyword weights; MiniLM = a small neural sentence model. Cosine similarity. Chunking. Reciprocal Rank Fusion. hit@k and MRR.
**Built:** ATT&CK parser (STIX graph: techniques, mitigations, detection analytics), chunker, two embedders, in-memory index with save/load, hybrid search, incident and campaign query builders, evaluation, CLI, 3 API endpoints, 15 tests (105 total).
**Learned from real data:** TF-IDF found the right technique first for only 4 of 14 queries; it fails when words differ ("probed ports" vs "service discovery").

## Session 14 — Phase 5 results (EXP-015)
**Learned:** meaning-based search beat keywords on natural queries (MRR 0.686 MiniLM, 0.746 hybrid vs 0.481), but keywords beat it on my templated incident queries (0.747 vs 0.206 / 0.371). The evaluation itself can be biased: I wrote the templates while checking them with TF-IDF, and five Bot incidents share one query.
**Habit:** decide how to choose BEFORE seeing results (here: gold MRR), then report everything, including the result that disagrees.
**Next:** Phase 6, the agent.

## Session 15 — Phase 6: the investigation agent
**Concepts:** an agent = a language model in a loop that can call tools, look at results and decide the next step. Tool use (function calling). Structured output via a "submit_report" tool. LangGraph state machine. Guardrails (grounding checks, human approval). Prompt injection. Token budgets.
**Built:** read-only tools, report schema + checks, LangGraph workflow with retry and budget, Claude client, free offline rule-based client (baseline), CLI with a paid-run safety flag, API endpoints, investigations table, 12 tests (117 total).
**Design choice to remember:** the safety does not rely on the prompt. The agent physically has no tool that can change anything, and its report is checked against what it actually retrieved.
**Added:** free LLM backends (Ollama local, Groq, OpenRouter) through one OpenAI-compatible client that translates message formats; 4 more tests (121 total).
**Added:** polite retry on free-tier rate limits (HTTP 429: wait, using Retry-After if given, then try again; clear error if the daily cap is hit). 123 tests.

## Session 16 — Phase 6 results (EXP-016, EXP-017 partial)
**Learned:** the rules catch almost every attack incident (16/17) but leave many small benign incidents "uncertain" and name techniques poorly (3/17). The free Groq model reasons more like an analyst (explores, names Active Scanning, considers an authorised scan) but gave different verdicts on two runs of the same incident, and once produced a malformed tool call. Free tiers cost time: about 15-20k tokens per investigation, many waits.
**Fixes:** malformed tool calls handed back to the model; temperature 0; smaller tool outputs; evaluation continues past single errors.
**Security lesson:** never paste an API key into a chat or file; revoke it if it leaks.
**EXP-017 result:** same 10 incidents, rules vs Groq: 6/7 attacks each; techniques 3/7 vs 4/7; Groq never said benign; ~17k tokens and 1-2 min per incident. Lesson: compare an LLM against a cheap baseline on the same cases before believing it helps.

