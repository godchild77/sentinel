# SENTINEL — Autonomous AI Security Analyst

Defensive-only platform: ingest security events, detect attacks (supervised ML), flag anomalies
(unsupervised), correlate alerts into incidents, explain predictions (SHAP), retrieve security
knowledge (RAG), investigate with an LLM agent, and write evidence-backed reports.
It never blocks accounts or modifies systems; a human approves everything.

## Status

| Phase | Scope | Hours (target) | State |
|---|---|---|---|
| 1 | Setup, data engineering, features, splits, event schema | 4-5 | **Done; run on real CIC-IDS2017 (see EXPERIMENTS.md)** |
| 2 | LogReg / RF / XGBoost / Isolation Forest, thresholds, SHAP | 8-10 | **2A in progress: metrics + baselines coded and tested on synthetic data; real run pending** |
| 3 | PyTorch autoencoder | 4-5 | not started |
| 4 | FastAPI, PostgreSQL, incident correlation | 5-6 | not started |
| 5 | RAG (Qdrant/Chroma + sentence-transformers) | 4-5 | not started |
| 6 | Claude API + LangGraph investigation agent | 5-6 | not started |
| 7 | React + TypeScript + Tailwind dashboard | 5-6 | not started |
| 8 | Docker, CI, MLflow, deploy, demo | 4-6 | not started |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                   # 29 tests, synthetic data only

# Real data: download CIC-IDS2017 from https://www.unb.ca/cic/datasets/ids-2017.html
# and put the CSVs in data/raw/cic-ids2017/  (prefer the TrafficLabelling variant: it has IPs + timestamps)
python scripts/eda.py                    # data profile -> reports/eda_profile.json
python -m sentinel.data.prepare          # clean -> split -> fit features on TRAIN -> data/processed/
```
Add `--max-rows-per-file 50000` to either command for a fast dev run.

```bash
# Phase 2A: baseline detectors (validation only; test is scored once with --evaluate-test)
python -m sentinel.models.train --models dummy logreg random_forest xgboost
python -m sentinel.models.train --models xgboost --drop-features destination_port   # ablation
```

## Layout

```
configs/default.yaml        all tunables (validated by sentinel.config)
src/sentinel/data/          schema, loader, cleaning, splitting, profile, prepare job
src/sentinel/features/      sklearn feature pipeline (fit on train, reused at serving time)
src/sentinel/models/        evaluation metrics, model factory, baseline training script
scripts/                    thin CLI entry points
tests/                      pytest; fixtures are SYNTHETIC and never used for metrics
data/ models/ mlruns/       git-ignored; reproduced from code
```

See ARCHITECTURE.md (decisions), LEARNING_LOG.md, EXPERIMENTS.md (real results only), INTERVIEW_NOTES.md.
