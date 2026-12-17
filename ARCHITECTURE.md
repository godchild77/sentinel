# Architecture

```
raw CSV -> loader (canonical names, labels) -> cleaning (audit) -> split (BEFORE any fitting)
        -> feature pipeline (fit on train) -> parquet + joblib   ==> Phase 2 models
```
Planned later: models -> FastAPI -> PostgreSQL (events, alerts, incidents) -> correlation ->
RAG + LangGraph agent (tools read real events only) -> reports -> React dashboard.

## Decision log

| ID | Decision | Why | Alternatives / trade-off |
|---|---|---|---|
| D-001 | Primary dataset: CIC-IDS2017 (TrafficLabelling variant preferred) | Wide attack variety; has source IP + timestamp, which incident correlation needs | UNSW-NB15 kept as a later out-of-distribution test. Both are synthetic lab traffic: benchmark scores do not predict production performance. Published research reports labelling/flow-extraction errors in the original CIC-IDS2017 release; we treat labels as noisy. |
| D-002 | Dedupe on features+label BEFORE splitting | Identical flows in train and test inflate scores (leakage) | Loses a little data; far more honest |
| D-003 | Training drops rows with inf/NaN; serving imputes (median from train) | A live event cannot be dropped | Imputation at serving can hide upstream bugs, so log it when it happens (todo Phase 4) |
| D-004 | Keep `destination_port` as a feature for now, flag as shortcut risk | Legit signal, but attacks target few victim ports, so models may memorise the lab | Phase 2 runs an ablation with it removed and reports the difference |
| D-005 | Default split = stratified-temporal (per class: past -> train, future -> test) | Closer to deployment than random; keeps every class in every split | Random split also kept to quantify how much it flatters models. Known caveat: CIC timestamps lack AM/PM, so verify ordering in EDA before trusting it. |
| D-006 | One sklearn Pipeline, saved with joblib, reused by the API | Avoids train/serve skew | Tied to sklearn versions; pin them in Docker |
| D-007 | Pydantic config + `NormalizedEvent` | Fail fast on bad config; one event shape for DB/API/agent | Slightly more code than plain dicts |
| D-008 | Loader drops rows with an empty label | EDA found 288,602 comma-only rows that became a fake "nan" attack class | Found by reading the EDA output, not by tests, so a regression test now covers it |
| D-009 | Phase 2 protocol: fit on train, pick threshold on validation, touch test once | Choosing a threshold on test is leakage by another route | Validation score at its own best threshold is slightly optimistic; the test score is the honest one |
| D-010 | Imbalance handled with class weights first | Simple, leaks nothing, no synthetic rows | Resampling/SMOTE kept as a later experiment |
| D-011 | Always report a majority-class "dummy" model | Shows accuracy is a trap on this data | None |
| D-012 | Hours 1-7 in CIC timestamps are shifted +12h (afternoon) | EDA showed hours 13-17 never occur while hours 1-5 hold ~1.5M flows: the source uses a 12-hour clock with no AM/PM. Without the fix, afternoon flows sort BEFORE morning flows and the temporal split is not truly past -> future | Heuristic: assumes captures ran ~09:00-17:00 (recalled from the dataset description, verify). Hour 8 is treated as morning. |
| D-013 | Isolation Forest in two modes: trained on benign only vs on all rows (labels ignored) | Compares "learn normal" with "hope attacks are rare"; anomaly detectors matter for unseen attacks | Floods (DDoS, DoS) are many and similar, so expect weak recall on them; measured, not assumed |
| D-014 | Split strategies compared by writing each to its own processed folder | Quantifies how much a random split flatters models | Costs one extra prepare run |
| D-015 | Trained models are saved as a `ModelBundle` (model + feature names + threshold + metadata) in `models/` (git-ignored) | The API in Phase 4 needs the exact columns, order and threshold; training and inference stay separate | Pickled models depend on library versions, so versions are stored and checked on load; Docker will pin them |
| D-016 | SHAP via TreeExplainer, only for XGBoost and random forest | Exact and fast for trees; units differ (log-odds vs probability) so they are reported | Features are shown in prepared units (log + standardised), which read as "standard deviations above typical", not raw bytes |
| D-017 | Report Brier score and a calibration table | Class weights inflate scores; thresholds must be chosen knowing scores are not true probabilities | A calibration step (isotonic / Platt) is possible later if the API must show real probabilities |
| D-018 | Autoencoder (PyTorch MLP, n -> 64 -> 32 -> 8 -> 32 -> 64 -> n, where n is the number of features after the pipeline), trained on benign rows only, reconstruction error as the anomaly score | Learns how features move together, which Isolation Forest cannot; unsupervised, so it needs no attack labels to learn | Variational or sequence autoencoders; richer features; autoencoder_all is kept only to measure contamination |
| D-019 | Early-stopping holdout and the score scale come from TRAIN benign rows; threshold from validation; inputs clipped to +/-10 standardized units | Same leakage rules as the tree models; clipping stops a few extreme flows dominating the squared-error loss | Clip value is a tunable guess, not evidence-based; test it |
| D-020 | Detector pickles plain weights, not the network class; torch is an optional extra (`deep`) | The network class is built inside a function so the rest of the project imports without torch; Python cannot pickle such a class | Later: ONNX or TorchScript export for the API |
| D-021 | Identity (IPs, ports, timestamp, raw destination port) saved in `*_identity.parquet` next to the feature files, same row order; `--identity-only` regenerates them and checks each row's label against the existing file | Correlation needs IPs and times, but they must never be model inputs; the check stops a misaligned file attaching the wrong IP to a flow | Row-order alignment is fragile; a stable row id would be sturdier |
| D-022 | Incidents = same source IP, new incident after 300 s of silence; pattern name and severity from fixed rules | Simple, explainable, needs no labels | Thresholds are guesses; NAT merges sources, address rotation splits them; patterns are reading aids, not detections |
| D-023 | SQLAlchemy 2.0 with portable types; SQLite by default, PostgreSQL by `DATABASE_URL`; `docker-compose.yml` for a local PostgreSQL | Zero-setup demos plus a real deployment path | Tested on SQLite only. No migrations tool yet (tables are created on start) |
| D-024 | Incidents are rebuilt in full from all alerts; analyst status is carried over when source and start time match | Simple and correct for batches | Incident ids change on each rebuild; incremental correlation not implemented |
| D-025 | API: optional `X-API-Key` (constant-time compare), batch size limit, strict input validation, validation errors that do not echo input, no response-action endpoints | Basic hardening; defensive-only by construction | Needs HTTPS and real authentication before any non-local use |
| D-026 | Replay uses the validation split; test needs `--allow-test` | The test split was spent in EXP-009 | Val threshold was tuned on val, so replay alert counts are slightly optimistic |
| D-027 | The scoring service holds the fitted feature pipeline and applies it to raw features | Same transform in training and serving (no train/serve skew) | Requests must carry every raw feature the pipeline was fitted on |
| D-028 | Campaigns: a layer above incidents. Two incidents join when (a) different sources hit the same host:port at overlapping times ("shared-target") or (b) one incident's source is a target of the other at overlapping times ("reverse-direction"); links are transitive (union-find). Incidents themselves are unchanged | EXP-012b: the Bot activity split into six incidents because grouping used source only | A popular server can link unrelated benign incidents; slack (300 s) is a guess; built after seeing EXP-012b, so its effect on the Bot case is not an unbiased test |
| D-029 | Tiny schema upgrade in `init_db`: add missing NULLABLE columns to existing tables (for example incidents.campaign_id) | Phase 4 databases keep working without being deleted | Not a migration tool; anything beyond adding nullable columns needs Alembic. The added column has no foreign-key constraint on SQLite |

