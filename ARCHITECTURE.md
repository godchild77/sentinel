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
