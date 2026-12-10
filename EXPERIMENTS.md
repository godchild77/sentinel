# Experiments

Only real, reproducible results go here. Numbers below come from the user's own runs
(`reports/eda_profile.json`, `data/processed/prepare_report.json`) on CIC-IDS2017
TrafficLabelling (GeneratedLabelledFlows).

## EXP-001: Phase 1 data profile and cleaning (real data)

- Raw CSV rows read: 3,119,345. Of these, **288,602 are comma-only rows with no label**; the
  first loader turned them into a fake class "nan" counted as attacks (EDA attack_rate 27.1%
  was wrong). Fixed in the loader (D-008). Real flows: 2,830,743 (matches the other CIC variant).
- Real attack share before cleaning: 557,646 / 2,830,743 = 19.7%.
- Cleaning (from prepare_report.json): 4,376 inf cells; 291,469 rows dropped for NaN
  (288,602 blank + 2,867 real); 306,848 duplicates removed; **2,521,028 rows kept**.
- Attack share after cleaning: 425,741 / 2,521,028 = **16.9%** (benign 2,095,287).
- 8 constant feature columns (bulk-rate / PSH / URG fields). Negative values exist in
  `init_win_bytes_*` (~1.0M and ~1.4M rows, probably a -1 "not recorded" placeholder: to confirm),
  and a few hundred rows with negative flow duration.
- Split: stratified_temporal, 70/15/15 -> train 1,764,720 / val 378,154 / test 378,154.

| Class | Raw | After cleaning | Removed (dups + NaN) | Train / Val / Test |
|---|---:|---:|---:|---|
| BENIGN | 2,273,097 | 2,095,287 | 7.8% | 1,466,701 / 314,293 / 314,293 |
| DoS Hulk | 231,073 | 172,846 | 25.2% | 120,992 / 25,927 / 25,927 |
| PortScan | 158,930 | 90,694 | 42.9% | 63,486 / 13,604 / 13,604 |
| DDoS | 128,027 | 128,014 | 0.0% | 89,610 / 19,202 / 19,202 |
| DoS GoldenEye | 10,293 | 10,286 | 0.1% | 7,200 / 1,543 / 1,543 |
| FTP - Patator | 7,938 | 5,931 | 25.3% | 4,152 / 890 / 889 |
| SSH - Patator | 5,897 | 3,219 | 45.4% | 2,253 / 483 / 483 |
| DoS slowloris | 5,796 | 5,385 | 7.1% | 3,769 / 808 / 808 |
| DoS Slowhttptest | 5,499 | 5,228 | 4.9% | 3,660 / 784 / 784 |
| Bot | 1,966 | 1,948 | 0.9% | 1,364 / 292 / 292 |
| Web Attack - Brute Force | 1,507 | 1,470 | 2.5% | 1,029 / 220 / 221 |
| Web Attack - XSS | 652 | 652 | 0.0% | 456 / 98 / 98 |
| Infiltration | 36 | 36 | 0.0% | 25 / 5 / 6 |
| Web Attack - Sql Injection | 21 | 21 | 0.0% | 15 / 3 / 3 |
| Heartbleed | 11 | 11 | 0.0% | 8 / 2 / 1 |

**Findings.** (1) Dedupe hit attacks much harder (23.7% of attack rows removed vs 7.8% of benign),
mostly PortScan, SSH-Patator, DoS Hulk and FTP-Patator: repetitive attacks create identical flows.
(2) Infiltration, SQL injection and Heartbleed have 1-6 test rows: their per-class metrics are
anecdotes, not statistics. (3) Attacks are ~17% of this benchmark; in a real network they are far
rarer, so real precision would be much worse than benchmark precision (base-rate effect).

**EXP-001b: timestamp hours (real data, user's eda_profile.json).** Hour counts: 1: 236,444; 2: 434,370;
3: 397,052; 4: 394,278; 5: 9,572; 8: 16,607; 9: 330,717; 10: 562,859; 11: 315,230; 12: 133,614.
Hours 13-17 never appear and hours 6-7 are empty, so hours 1-5 are afternoon flows written without
PM. The loader now adds 12h to hours below 8 (D-012). After this fix, re-run `prepare` because the
temporal split order changes, and expect hours 8-17 in the new profile.

## EXP-002: Phase 2A baselines (real data, VALIDATION split only)

Setup: stratified_temporal split with the AM/PM fix (D-012); train = stratified 300,000-row sample of
the 1,764,720-row train split (attack rate 16.9%); evaluated on all 378,154 validation rows
(attack rate 16.89%). Command: `python -m sentinel.models.train --models dummy logreg random_forest xgboost`.
Numbers copied from the user's terminal output. Test split NOT touched yet. Total run time about 35 s.
After the fix the profile shows hours 8-17 only (counts 16,607 / 330,717 / 562,859 / 315,230 / 133,614 /
236,444 / 434,370 / 397,052 / 394,278 / 9,572 for hours 8..17).

**Threshold 0.5**

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | Accuracy | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| dummy | 0.0000 | 0.0000 | 0.0000 | 0.1689 | 0.5000 | 0.8311 | 0.0000 |
| logreg | 0.6002 | 0.9900 | 0.7473 | 0.7628 | 0.9619 | 0.8870 | 0.1340 |
| random_forest | 0.9831 | 0.9910 | 0.9870 | 0.9902 | 0.9979 | 0.9956 | 0.0035 |
| xgboost | 0.7395 | 0.9953 | 0.8485 | 0.9918 | 0.9983 | 0.9400 | 0.0712 |

**Threshold chosen for best F1 on validation** (slightly optimistic: chosen and scored on the same split)

| Model | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|
| logreg | 0.6518 | 0.9382 | 0.7692 | 0.1018 |
| random_forest | 0.9831 | 0.9910 | 0.9871 | 0.0035 |
| xgboost | 0.9836 | 0.9879 | 0.9857 | 0.0034 |

**Threshold for precision >= 0.90:** random_forest precision 0.9317, recall 0.9924, FPR 0.0148;
xgboost precision 0.9007, recall 0.9927, FPR 0.0222; logreg and dummy never reach 0.90 precision.

**Top features (importance).** random_forest: average_packet_size 0.094, packet_length_variance 0.060,
packet_length_std 0.056, bwd_packet_length_std 0.055, packet_length_mean 0.052, bwd_bytes_per_packet 0.050,
destination_port 0.048. xgboost: average_packet_size 0.393, bwd_packet_length_std 0.378, then nothing above 0.025.

**Observations (not conclusions).**
1. Dummy accuracy 0.8311 = 1 - attack rate with recall 0: accuracy is a trap here.
2. XGBoost at threshold 0.5 is trigger-happy (precision 0.74) because of `scale_pos_weight`; moving the
   threshold on validation lifts F1 from 0.8485 to 0.9857 with the same model. The threshold matters.
3. The linear model is clearly weaker (PR-AUC 0.76): attack vs benign is not linearly separable in these features.
4. XGBoost puts ~77% of its importance on two packet-size features. Hypothesis to test: ablate them, and
   ablate destination_port, and see how much the score drops. Importance among correlated features is not causal.
5. Scores near 0.99 are common on CIC-IDS2017 and do not transfer to real networks (lab data, few hosts).

Next: test split once (`--evaluate-test`), ablations, random-vs-temporal split comparison.
