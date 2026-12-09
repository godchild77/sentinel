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
