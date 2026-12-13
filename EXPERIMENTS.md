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

## EXP-003: Isolation Forest, unsupervised (real data, validation)

Same setup as EXP-002 (300,000-row train sample; 378,154 validation rows). `iforest_benign` fits on benign
rows only; `iforest_all` fits on everything and ignores labels. 200 trees, 256 samples per tree.

| Model / threshold | Precision | Recall | F1 | PR-AUC | ROC-AUC | FPR |
|---|---:|---:|---:|---:|---:|---:|
| iforest_benign at 0.5 | 0.3802 | 0.9933 | 0.5500 | 0.5549 | 0.9103 | 0.3290 |
| iforest_benign, best F1 | 0.6096 | 0.7246 | 0.6622 | 0.5549 | 0.9103 | 0.0943 |
| iforest_all at 0.5 | 0.3030 | 0.4432 | 0.3599 | 0.2755 | 0.7466 | 0.2072 |
| iforest_all, best F1 | 0.3042 | 0.7569 | 0.4340 | 0.2755 | 0.7466 | 0.3517 |

Share of each true class flagged at the best-F1 threshold (BENIGN = false-alarm rate, attacks = recall):

| Class (val rows) | iforest_benign | iforest_all |
|---|---:|---:|
| BENIGN (314,293) | 0.0943 | 0.3517 |
| DoS Hulk (25,927) | 0.9921 | 0.4765 |
| DDoS (19,202) | 0.8959 | 0.9364 |
| PortScan (13,604) | 0.0246 | 0.9958 |
| DoS GoldenEye (1,543) | 0.4556 | 0.6669 |
| FTP - Patator (890) | 0.5865 | 1.0000 |
| DoS slowloris (808) | 0.9839 | 1.0000 |
| DoS Slowhttptest (784) | 0.9911 | 0.9987 |
| SSH - Patator (483) | 0.0000 | 0.9296 |
| Bot (292) | 0.6781 | 0.6918 |
| Web Attack - Brute Force (220) | 0.0500 | 0.8864 |
| Web Attack - XSS (98) | 0.0306 | 0.9694 |
| Infiltration (5) / SQL injection (3) / Heartbleed (2) | 1.0 / 0.0 / 1.0 | 1.0 / 0.0 / 1.0 |

Observations: (1) Unsupervised is far weaker than supervised (best F1 0.66 vs 0.99). (2) Benign-only learned a
useful notion of "normal": it flags floods (DoS Hulk, slowloris, Slowhttptest, DDoS) but almost completely misses
PortScan, SSH-Patator and web attacks, which look like ordinary small flows. (3) Fitting on everything (labels
ignored) makes it flag a third of benign traffic, so contaminating the training data with attacks hurts badly.
(4) The last three rows have 2-5 examples: anecdotes only.

## EXP-004: ablations, temporal split (real data, validation, best-F1 threshold)

Command order read from the user's terminal: first `--drop-features destination_port`, then
`--drop-features average_packet_size bwd_packet_length_std`.

| Run | Model | Precision | Recall | F1 | PR-AUC |
|---|---|---:|---:|---:|---:|
| EXP-002 baseline | random_forest | 0.9831 | 0.9910 | 0.9871 | 0.9902 |
| EXP-002 baseline | xgboost | 0.9836 | 0.9879 | 0.9857 | 0.9918 |
| drop destination_port | random_forest | 0.9827 | 0.9898 | 0.9862 | 0.9750 |
| drop destination_port | xgboost | 0.9809 | 0.9916 | 0.9862 | 0.9909 |
| drop 2 packet-size features | random_forest | 0.9834 | 0.9907 | 0.9870 | 0.9753 |
| drop 2 packet-size features | xgboost | 0.9827 | 0.9711 | 0.9769 | 0.9880 |

At threshold 0.5, XGBoost still over-alarms (precision 0.7757 and 0.6571). Observations: removing the features
barely moves tuned F1 (largest drop: XGBoost 0.9857 to 0.9769), because many packet-length features carry the
same information and the models switch to them. Random forest's PR-AUC fell from 0.990 to about 0.975 in both
ablations while its tuned F1 stayed put, so ranking at the very top got slightly worse: not "no effect".
Importance in one run does not mean necessity.

## EXP-005: random vs temporal split (real data, validation)

Random split prepared with `--split-strategy stratified_random --processed-dir data/processed/random`
(same cleaning: 288,602 empty-label rows dropped, 1,471,716 flows shifted +12h, 306,848 duplicates removed,
2,521,028 rows kept; split 1,764,720 / 378,154 / 378,154).

| Split | Model | F1 (best F1 thr.) | PR-AUC | F1 at 0.5 | Precision at 0.5 |
|---|---|---:|---:|---:|---:|
| temporal | random_forest | 0.9871 | 0.9902 | 0.9870 | 0.9831 |
| random | random_forest | 0.9965 | 0.9997 | 0.9964 | 0.9960 |
| temporal | xgboost | 0.9857 | 0.9918 | 0.8485 | 0.7395 |
| random | xgboost | 0.9973 | 0.9998 | 0.9969 | 0.9945 |

Observations: the random split looks clearly easier: 1 - F1 is about 3.7x larger on the temporal split for random
forest (0.0129 vs 0.0035). XGBoost's 0.5 threshold is fine on the random split but over-alarms on the temporal
one, which suggests a shift between earlier and later flows that the model's confidence does not handle
(hypothesis, not tested). The temporal numbers are the more honest estimate.

## EXP-006: calibration and Brier score (temporal split, validation)

Brier: xgboost 0.0426, random_forest 0.0168 (lower is better). Saved thresholds: xgboost 0.9858, random_forest 0.4952.

XGBoost (mean predicted score vs observed attack rate): 0.0-0.1: 0.0005 vs 0.0008 (n 276,429) | 0.1-0.2: 0.149 vs
0.001 | 0.2-0.3: 0.261 vs 0.018 | 0.3-0.4: 0.358 vs 0.001 | 0.4-0.5: 0.449 vs 0.009 | 0.5-0.6: 0.549 vs 0.012 |
0.6-0.7: 0.643 vs 0.014 | 0.7-0.8: 0.758 vs 0.008 | 0.8-0.9: 0.840 vs 0.009 | 0.9-1.0: 0.995 vs 0.911 (n 69,547).
Random forest: 0.0-0.1: 0.0018 vs 0.0011 (n 274,468) | 0.3-0.4: 0.372 vs 0.003 (n 29,445) | 0.4-0.5: 0.432 vs 0.055 |
0.5-0.6: 0.539 vs 0.540 (n 63) | 0.6-0.7: 0.663 vs 0.879 | 0.7-0.8: 0.759 vs 0.839 | 0.8-0.9: 0.856 vs 0.918 |
0.9-1.0: 0.999 vs 0.985 (n 63,575).

Observations: XGBoost scores are not probabilities: between 0.1 and 0.9 under 2% of flows are real attacks, and
even in the top bin 8.9% (about 6,200 of 69,547) are benign. Only the very top scores mean attack, hence the
threshold 0.9858. Random forest is closer to calibrated at the top and has a clean gap around 0.5.
Class weighting inflates scores; ranking quality (PR-AUC) is unaffected.

## EXP-007: SHAP explanations (temporal split, validation sample of 3,000 rows)

Global importance, mean |SHAP|. XGBoost (log-odds): init_win_bytes_forward 1.771, init_win_bytes_backward 1.607,
destination_port 1.604, bwd_packet_length_std 1.569, average_packet_size 0.975, fwd_packet_length_max 0.728.
Random forest (probability): destination_port 0.0364, average_packet_size 0.0344, bwd_packet_length_std 0.0342,
total_length_of_bwd_packets 0.0268, init_win_bytes_backward 0.0260.

Examples (XGBoost, threshold 0.986): correct hit, DoS Hulk, score 1.000, driven by bwd_packet_length_std (+6.60).
Worst false alarm, a BENIGN flow scored 1.000: unusually small average_packet_size (z = -1.07, +3.08), high bwd_packets_s
(+1.41), psh_flag_count (+1.24). Worst miss, a Bot flow scored 0.046: fwd_iat_min (-2.01) and bwd_header_length (-1.84)
pushed it toward benign. Random forest picked the same false-alarm and missed-bot flows (same feature values), so
these look like genuinely hard or doubtful cases.

Observations: (1) SHAP ranks init_win_bytes_forward/backward and destination_port at the top for XGBoost, while XGBoost's
built-in importance ranked average_packet_size and bwd_packet_length_std first: different importance measures disagree,
so report which one you mean. (2) destination_port is heavily used yet dropping it did not hurt (EXP-004): used is not
needed. (3) Hypothesis to test: initial TCP window sizes may reflect the lab machines' operating systems rather than
attack behaviour (a shortcut). Next ablation: drop init_win_bytes_forward, init_win_bytes_backward and destination_port together.

## Tentative conclusions after Phase 2 (so far)
1. Tree models detect these attacks very well on this benchmark (tuned F1 about 0.986, time-based split).
2. The random split overstates performance; use the time-based numbers.
3. Unsupervised Isolation Forest is much weaker and finds different attacks: a possible complementary alert for
   unknown floods, not a replacement.
4. Scores must be thresholded on validation; they are not probabilities.
5. None of this shows real-network performance (lab data, 2017, possible shortcuts).

## EXP-008: shortcut test, drop init_win_bytes_forward, init_win_bytes_backward and destination_port (validation)

Command: `--models random_forest xgboost --drop-features init_win_bytes_forward init_win_bytes_backward destination_port`
(300,000-row train sample, temporal split).

| Run | Model | Precision | Recall | F1 (best F1 thr.) | PR-AUC | Brier |
|---|---|---:|---:|---:|---:|---:|
| EXP-002 (all features) | random_forest | 0.9831 | 0.9910 | 0.9871 | 0.9902 | 0.0168 |
| EXP-008 (3 dropped) | random_forest | 0.9824 | 0.9888 | 0.9855 | 0.9906 | 0.0116 |
| EXP-002 (all features) | xgboost | 0.9836 | 0.9879 | 0.9857 | 0.9918 | 0.0426 |
| EXP-008 (3 dropped) | xgboost | 0.9796 | 0.9864 | 0.9830 | 0.9875 | 0.0267 |

At threshold 0.5 XGBoost still over-alarms (precision 0.8069, FPR 0.0481).

Observations: removing all three features the SHAP analysis ranked highest costs at most 0.0027 F1 (XGBoost) and
0.0016 (random forest); random forest PR-AUC is unchanged. The hypothesis that these features act as a lab-specific
shortcut the models cannot do without is NOT supported on this dataset: other features carry the same information.
This does not prove the features are harmless (the dataset is one lab, so a shortcut shared by all its machines would
not show up here); it shows the scores do not depend on them. Brier improved for both models without the features
(random forest 0.0168 to 0.0116; xgboost 0.0426 to 0.0267); we have not investigated why.

## EXP-009: test split, scored once, threshold frozen from validation

Command: `--models random_forest xgboost --evaluate-test --show-per-class`. Model choice was declared BEFORE the run:
random forest primary (lower Brier, same tuned F1, sensible default threshold), XGBoost reported as secondary, no
switching afterwards. Validation numbers reproduced EXP-002 exactly (fixed seed). Thresholds: random forest 0.4952,
xgboost 0.9858 (best F1 on validation). Test split: 378,154 flows, the latest 15% of each class.

| Split | Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | FPR | Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| validation | random_forest | 0.9831 | 0.9910 | 0.9871 | 0.9902 | 0.9979 | 0.0035 | 0.0168 |
| TEST | random_forest | 0.9983 | 0.9674 | 0.9826 | 0.9981 | 0.9995 | 0.0003 | 0.0055 |
| validation | xgboost | 0.9836 | 0.9879 | 0.9857 | 0.9918 | 0.9983 | 0.0034 | 0.0426 |
| TEST | xgboost | 0.9998 | 0.9165 | 0.9563 | 0.9996 | 0.9999 | 0.0000 | 0.0015 |

Observations: (1) The ranking quality (PR-AUC, ROC-AUC) is as good or better on test than on validation, and the
false-alarm rate is lower. (2) Recall dropped: random forest missed about 3.3% of attacks on test vs 0.9% on
validation; XGBoost about 8.4% vs 1.2%. So the F1 fell (0.9826 and 0.9563) because the validation threshold was too
strict for the test period, not because the model stopped separating attacks from benign. (3) XGBoost, whose
threshold (0.9858) sits very high on an uncalibrated score, lost the most. (4) Likely explanation, NOT tested: the
score distribution shifts between the validation and test time periods, so a threshold tuned on one period does not
carry over. We did not look at what threshold would have worked on test, because tuning on test would spoil it.
(5) Per-class test numbers were not printed (the flag prints validation per-class only).

The test set is now spent: do not tune anything further against it.

## Phase 2 conclusions (final)
1. Tree models separate these attacks from benign traffic very well on this benchmark (validation F1 about 0.986,
   test PR-AUC 0.998-0.9996).
2. The headline honest number is the TEST result at a threshold chosen on validation: F1 0.9826 (random forest)
   and 0.9563 (XGBoost). Do not quote the validation F1 as the final result.
3. Random split flatters the models; use time-based numbers.
4. Unsupervised Isolation Forest (F1 0.66) catches floods but misses scans and brute force: possible complementary
   alert, not a replacement.
5. XGBoost scores are not probabilities; random forest is better calibrated.
6. Dropping the top SHAP features (init_win_bytes_*, destination_port) cost little: no evidence of dependence.
7. A fixed threshold is fragile across time: it lost recall on the later test period. Phase 4+ should monitor
   alert rates and recheck thresholds on recent data.
8. Limits: one lab dataset from 2017, possible label noise, rare classes with 2-36 examples, one seed, 300,000-row
   training sample (not the full 1.76M training rows).
