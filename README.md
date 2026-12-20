# SENTINEL — Autonomous AI Security Analyst

Defensive-only platform: ingest security events, detect attacks (supervised ML), flag anomalies
(unsupervised), correlate alerts into incidents, explain predictions (SHAP), retrieve security
knowledge (RAG), investigate with an LLM agent, and write evidence-backed reports.
It never blocks accounts or modifies systems; a human approves everything.

## Status

| Phase | Scope | Hours (target) | State |
|---|---|---|---|
| 1 | Setup, data engineering, features, splits, event schema | 4-5 | **Done; run on real CIC-IDS2017 (see EXPERIMENTS.md)** |
| 2 | LogReg / RF / XGBoost / Isolation Forest, thresholds, SHAP | 8-10 | **Done on real data (EXP-002..009 in EXPERIMENTS.md); test split scored once** |
| 3 | PyTorch autoencoder | 4-5 | **Done on real data (EXP-010, EXP-011); validation only** |
| 4 | FastAPI, PostgreSQL, incident correlation | 5-6 | **Done; real validation replay recorded (EXP-012). 4b campaigns done (EXP-013)** |
| 5 | RAG over MITRE ATT&CK (TF-IDF, MiniLM, hybrid) | 4-5 | **Done: TF-IDF, MiniLM and hybrid measured (EXP-014, EXP-015); hybrid is the default** |
| 6 | Investigation agent (LangGraph; offline, free LLMs or Claude) | 6-7 | **Done: offline baseline (EXP-016) and free Groq LLM comparison (EXP-017)** |
| 7 | React + TypeScript + Tailwind dashboard | 5-6 | not started |
| 8 | Docker, CI, MLflow, deploy, demo | 4-6 | not started |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,explain]"      # explain = SHAP (needs numba; skip if it fails to install)
pytest                                   # 47 tests, synthetic data only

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

# Phase 2B: anomaly detection, ablations, random-vs-temporal split
python -m sentinel.models.train --models iforest_benign iforest_all --show-per-class
python -m sentinel.models.train --models random_forest xgboost --drop-features average_packet_size bwd_packet_length_std
python -m sentinel.data.prepare --split-strategy stratified_random --processed-dir data/processed/random
python -m sentinel.models.train --processed-dir data/processed/random --models random_forest xgboost

# Phase 2B-2: calibration, saved models, SHAP explanations
python -m sentinel.models.train --models xgboost random_forest --calibration --save-model
python -m sentinel.models.explain --model-path models/xgboost.joblib
python -m sentinel.models.explain --model-path models/random_forest.joblib

# Phase 3: autoencoder (needs PyTorch: pip install -e ".[dev,explain,deep]")
python -m sentinel.models.train --models autoencoder_benign autoencoder_all --show-per-class
python -m sentinel.models.train --models autoencoder_benign iforest_benign --per-class-at-fpr 0.01
python -m sentinel.models.train --models autoencoder_benign --ae-epochs 100

# Phase 4: API, database, incidents (pip install -e ".[dev,explain,deep,api]")
python -m sentinel.data.prepare --identity-only        # adds IPs/timestamps next to the features
python -m sentinel.service.replay --model-path models/random_forest.joblib --split val --reset
uvicorn sentinel.api.main:app --reload                 # then open http://127.0.0.1:8000/docs
# Phase 4b: the same replay now also prints campaigns (groups of related incidents); API: GET /campaigns

# Phase 5: knowledge retrieval over MITRE ATT&CK (pip install -e ".[dev,explain,deep,api,rag]")
python -m sentinel.rag fetch                            # downloads ATT&CK once (about 55 MB)
python -m sentinel.rag build --embedder all             # TF-IDF + MiniLM indexes
python -m sentinel.rag evaluate --embedders tfidf minilm hybrid --show-queries
python -m sentinel.rag evaluate-incidents --embedders tfidf minilm hybrid
python -m sentinel.rag explain-incident 14 --embedder hybrid
# API: GET /incidents/{id}/context, GET /campaigns/{id}/context, POST /knowledge/search

# Phase 6: investigation agent (pip install -e ".[dev,explain,deep,api,rag,agent]")
python -m sentinel.agent investigate 14                 # free offline rule-based agent
python -m sentinel.agent evaluate                       # all labelled incidents, offline
# Free LLMs: --llm ollama (local; install Ollama, then: ollama pull qwen3:8b)
#            --llm groq   (set $env:GROQ_API_KEY)  |  --llm openrouter ($env:OPENROUTER_API_KEY)
# Claude (PAID): set $env:ANTHROPIC_API_KEY first, then add  --llm claude --allow-paid
# API: POST /incidents/{id}/investigate, GET /incidents/{id}/investigations, GET /investigations/{id}
```

## Layout

```
configs/default.yaml        all tunables (validated by sentinel.config)
src/sentinel/data/          schema, loader, cleaning, splitting, profile, prepare job
src/sentinel/features/      sklearn feature pipeline (fit on train, reused at serving time)
src/sentinel/models/        evaluation metrics, model factory, baseline training script
src/sentinel/service/       scoring service, database, incident correlation, replay job
src/sentinel/api/           FastAPI application
src/sentinel/rag/           ATT&CK parsing, embedders, vector index, queries, retrieval evaluation
src/sentinel/agent/         investigation agent: tools, LangGraph workflow, report checks, LLM clients
scripts/                    thin CLI entry points
tests/                      pytest; fixtures are SYNTHETIC and never used for metrics
data/ models/ mlruns/       git-ignored; reproduced from code
```

See ARCHITECTURE.md (decisions), LEARNING_LOG.md, EXPERIMENTS.md (real results only), INTERVIEW_NOTES.md.
