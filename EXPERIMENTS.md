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

## EXP-010: autoencoder, unsupervised (real data, validation, temporal split)

Same 300,000-row train sample and 378,154 validation rows as EXP-002/003. Network: features -> 64 -> 32 -> 8 -> 32 ->
64 -> features, Adam lr 0.001, batch 512, at most 30 epochs, early stopping patience 3 on a 10% holdout of the
TRAIN rows (never validation). Inputs clipped to +/-10. `autoencoder_benign` trains on benign rows only;
`autoencoder_all` trains on every row and ignores labels. Fit time about 83 s and 122 s on the user's machine.
Test split NOT used.

| Model / threshold | Precision | Recall | F1 | PR-AUC | ROC-AUC | FPR |
|---|---:|---:|---:|---:|---:|---:|
| autoencoder_benign at 0.5 | 0.5297 | 0.7616 | 0.6248 | 0.8142 | 0.9485 | 0.1374 |
| autoencoder_benign, best F1 | 0.9234 | 0.6140 | 0.7375 | 0.8142 | 0.9485 | 0.0104 |
| autoencoder_benign, precision >= 0.90 | 0.9002 | 0.6204 | 0.7346 | 0.8142 | 0.9485 | 0.0140 |
| autoencoder_all at 0.5 | 0.0757 | 0.0104 | 0.0182 | 0.1591 | 0.5290 | 0.0257 |
| autoencoder_all, best F1 | 0.2232 | 0.9961 | 0.3647 | 0.1591 | 0.5290 | 0.7043 |
| iforest_benign, best F1 (EXP-003) | 0.6096 | 0.7246 | 0.6622 | 0.5549 | 0.9103 | 0.0943 |
| random_forest, best F1 (EXP-002, supervised) | 0.9831 | 0.9910 | 0.9871 | 0.9902 | 0.9979 | 0.0035 |

`autoencoder_all` never reached 90% precision at any threshold.

Share of each true class flagged at each model's own best-F1 threshold (BENIGN = false-alarm rate). NOTE the
detectors sit at different false-alarm rates (autoencoder 1.0% vs Isolation Forest 9.4%), so this is not an equal comparison.

| Class (val rows) | autoencoder_benign | iforest_benign (EXP-003) | autoencoder_all |
|---|---:|---:|---:|
| BENIGN (314,293) | 0.0104 | 0.0943 | 0.7043 |
| DoS Hulk (25,927) | 0.9713 | 0.9921 | 0.9980 |
| DDoS (19,202) | 0.1877 | 0.8959 | 0.9913 |
| PortScan (13,604) | 0.6906 | 0.0246 | 1.0000 |
| DoS GoldenEye (1,543) | 0.1724 | 0.4556 | 1.0000 |
| FTP - Patator (890) | 0.0000 | 0.5865 | 1.0000 |
| DoS slowloris (808) | 0.6597 | 0.9839 | 1.0000 |
| DoS Slowhttptest (784) | 0.2832 | 0.9911 | 1.0000 |
| SSH - Patator (483) | 0.0000 | 0.0000 | 1.0000 |
| Bot (292) | 0.0000 | 0.6781 | 0.9110 |
| Web Attack - Brute Force (220) | 0.0000 | 0.0500 | 1.0000 |
| Web Attack - XSS (98) | 0.0000 | 0.0306 | 1.0000 |
| Infiltration (5) / SQL injection (3) / Heartbleed (2) | 1.0 / 0.0 / 1.0 | 1.0 / 0.0 / 1.0 | 1.0 each |

Training curves (holdout MSE in standardized units): autoencoder_benign ran all 30 epochs without early stopping,
holdout 0.07117 at epoch 1, 0.01234 at epoch 25, 0.01187 at epoch 30, train 0.01158. autoencoder_all: holdout 0.01432,
train 0.01377 at epoch 30.

Observations:
1. Trained on benign only, the autoencoder ranks flows clearly better than Isolation Forest (PR-AUC 0.8142 vs 0.5549,
   ROC-AUC 0.9485 vs 0.9103) and at its best-F1 point has a 1.0% false-alarm rate instead of 9.4%. It is still far
   below the supervised models (best F1 0.7375 vs 0.9871), as expected without attack labels.
2. (SUPERSEDED by EXP-011: at equal false alarms this does not hold.) The two unsupervised detectors seemed to catch different attacks: the autoencoder flags PortScan (69% vs 2.5%) while
   Isolation Forest flags DDoS (90% vs 19%), FTP-Patator, Bot and the slow DoS attacks far more. Caveat: Isolation Forest
   was run at 9.4% false alarms, so some of its recall is just more alarms. EXP-011 compares at equal false-alarm rates.
3. Both miss SSH-Patator entirely; the autoencoder also flags none of Bot, FTP-Patator, Web brute force or XSS.
4. Training on all rows breaks it: ROC-AUC 0.5290 is about a coin flip, PR-AUC 0.1591 is below the validation attack
   share (about 0.169, from the dummy accuracy 0.8311 in EXP-002), and at best F1 it flags 70% of benign. Same lesson as
   Isolation Forest (iforest_all PR-AUC 0.2755), stronger here. Likely reason, NOT tested: with 17% attacks in
   training, the network learns to rebuild the repetitive attack flows too, so errors stop separating the classes.
5. The 0.5 default means "error equals the 99th percentile of held-out benign TRAIN flows", yet 13.7% of validation
   benign flows exceed it. Validation is later in time than train, so this is consistent with the shift hypothesis from
   EXP-009 (hypothesis only; random-vs-temporal for the autoencoder was not run).
6. Not converged: holdout loss was still falling slowly at epoch 30 (cap reached). More epochs may help; untested.
7. Rare classes (2-5 rows) are anecdotes. Brier for these scores is not meaningful (scores are squashed errors, not probabilities).

## EXP-011: fair comparison at equal false alarms, and longer training (real data, validation)

Part A: `--models autoencoder_benign iforest_benign --per-class-at-fpr 0.01`. Both detectors set to flag about 1% of benign
flows (actual 0.0100 each). The first 30 epochs of the autoencoder reproduced EXP-010 exactly (fixed seed).

| At 1.00% false alarms | Precision | Recall | F1 |
|---|---:|---:|---:|
| autoencoder_benign | 0.9257 | 0.6128 | 0.7374 |
| iforest_benign | 0.2575 | 0.0171 | 0.0320 |

| Class (val rows) | autoencoder_benign | iforest_benign |
|---|---:|---:|
| DoS Hulk (25,927) | 0.9713 | 0.0011 |
| DDoS (19,202) | 0.1875 | 0.0000 |
| PortScan (13,604) | 0.6851 | 0.0037 |
| DoS GoldenEye (1,543) | 0.1724 | 0.0032 |
| FTP - Patator (890) | 0.0000 | 0.0000 |
| DoS slowloris (808) | 0.6597 | 0.6448 |
| DoS Slowhttptest (784) | 0.2832 | 0.6097 |
| SSH - Patator (483), Bot (292), Web BF (220), XSS (98) | 0.0000 each | 0.0000 each |
| Infiltration (5) / SQL injection (3) / Heartbleed (2) | 1.0 / 0.0 / 1.0 | 1.0 / 0.0 / 1.0 |

Observations: (1) At equal false alarms the autoencoder is far better: 61% of attacks vs 1.7%. (2) Isolation Forest's
earlier catches of DoS Hulk, DDoS and PortScan came from its 9.4% false-alarm rate; at 1% it gets almost none. The
"complementary detectors" idea from EXP-010 is mostly an artifact of unequal alarm rates. (3) The one place
Isolation Forest is better is DoS Slowhttptest (61% vs 28%); slowloris is about equal. (4) Neither detects SSH-Patator,
Bot, web brute force or XSS at 1% false alarms. (5) Last three rows have 2-5 examples: anecdotes.

Part B: `--models autoencoder_benign --ae-epochs 100`. Early stopping ended training at epoch 54 and restored the best epoch
(holdout loss 0.01029, about 3.6 minutes); 30-epoch run had holdout loss 0.01187.

| Autoencoder | Best-F1 precision | Best-F1 recall | Best F1 | Recall at precision 0.90 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| 30 epochs (EXP-010) | 0.9234 | 0.6140 | 0.7375 | 0.6204 | 0.8142 | 0.9485 |
| up to 100, stopped at 54 | 0.5616 | 0.8970 | 0.6907 | 0.5332 | 0.7830 | 0.9402 |

Observations: (1) Training longer reduced the rebuild error on held-out normal training flows but made DETECTION worse on
validation (PR-AUC 0.8142 to 0.7830; recall at 90% precision 0.62 to 0.53). Lower reconstruction loss is not the same as a
better detector. (2) Likely reason, NOT tested: a better-trained network also rebuilds attack flows better, shrinking the
gap. (3) The best-F1 point moved to a different regime (14.2% false alarms), so best F1 is a shaky summary for weak
detectors; the fixed false-alarm view is more reliable. (4) Decision: keep the 30-epoch configuration. This was chosen on
validation after trying two settings. No autoencoder number was computed on the test split.

## Phase 3 conclusions (final)
1. An autoencoder trained on benign flows only is a useful unsupervised detector here: at 1% false alarms it flags 61%
   of attacks (precision 0.93), versus 1.7% for Isolation Forest. It is still much weaker than the supervised models
   (best F1 0.74 vs 0.99), which is the price of needing no attack labels.
2. Strong on floods and scans (DoS Hulk 97%, PortScan 69%, slowloris 66%); blind to SSH-Patator, Bot, FTP-Patator, web
   brute force and XSS.
3. Training on all rows destroys it (ROC-AUC 0.53): it needs a clean baseline of normal traffic.
4. More training did not help (PR-AUC fell). Reconstruction loss is not the metric to optimise.
5. Compare detectors at equal false-alarm rates. Unequal rates produced a wrong conclusion in EXP-010 that EXP-011 corrected.
6. Limits: one dataset (2017 lab), one seed, 300,000-row sample, validation only (the test split was spent in EXP-009),
   rare classes of 2-5 rows, hypotheses above untested.

## EXP-012: replay of the validation split through the Phase 4 system (real data)

Command: `python -m sentinel.service.replay --model-path models/random_forest.joblib --split val --reset`.
Random forest bundle, threshold 0.4952 (chosen on validation), correlation gap 300 s, rules fixed before the run.
Database: SQLite. Labels are used only in the evaluation below, never for grouping. Test split not used.

Detector on the replayed flows: 378,154 flows scored, 64,376 alerts, precision 0.9831, recall 0.9910 (identical to
EXP-002 validation, so the service reproduces the offline result end to end).
Alerts: 63,289 real attacks and 1,087 false alarms. Incidents: 66, an average of 975.39 alerts per incident.
By purity: 48 incidents made only of false alarms, 17 at least 90% real attacks, 1 mixed. Severity: 37 low, 17 medium, 12 high.

| Pattern name | Incidents | Alerts | Real-attack share | Top true labels (top 5 only) |
|---|---:|---:|---:|---|
| isolated | 37 | 45 | 0.022 | BENIGN 44, SQL injection 1 |
| mixed | 16 | 96 | 0.500 | BENIGN 48, Bot 46, Infiltration 2 |
| port-scan-like | 3 | 14,603 | 0.933 | PortScan 13,604, BENIGN 971, Bot 28 |
| repeated-single-target | 10 | 49,632 | 1.000 (rounded) | DoS Hulk 25,895, DDoS 19,181, GoldenEye 1,403, FTP-Patator 890, slowloris 808 |

By subtraction (1,087 - 44 - 48 - 971) the repeated-single-target incidents contain about 24 benign alerts, so
"1.000" is rounded, not exactly pure. Their remaining labels (not printed) are presumably the other attacks, such as
SSH-Patator and web attacks; this was not checked.

Observations:
1. Huge compression: 64,376 alerts became 66 incidents, and 99.8% of alerts (64,235) sit in just 13 of them
   (port-scan-like and repeated-single-target). The ratio is largely a benchmark artifact: sustained floods and scans
   from few sources. A real network would compress far less.
2. Small incidents are mostly noise: "isolated" incidents were 97.8% benign (44 of 45 alerts). This is a possible
   triage signal, but the one real alert among them was an SQL injection, a rare class, so a rule that hides
   isolated incidents would hide low-and-slow attacks.
3. False alarms hide inside real incidents: 971 of the 1,087 false-alarm alerts (89%) were absorbed into the
   three port-scan-like incidents. Checked in EXP-012b: the benign-labelled alerts come from the same source address
   as the labelled scan. Grouping by source IP therefore also hides false alarms, which makes those incidents look slightly
   less pure than the attack behind them.
4. The pattern names are too coarse to name the attack: repeated-single-target holds DoS Hulk, DDoS, FTP-Patator and
   slowloris together. It says "one source hammering one target", which is true, but not which attack.
5. 48 of 66 incidents are all false alarms, but they hold few alerts (the false alarms outside the scan incidents
   total 116), so they are cheap to read.
6. Limits: validation split with a threshold tuned on it (optimistic), one dataset, rules set by guess, top-5 labels only,
   no check yet of which source IPs the incidents use.

Possible follow-ups (not done): list the source IPs of the 66 incidents and test observation 3; split incident
patterns finer using the detector's per-attack information; rerun with a shorter gap to see how sensitive the incident
count is.

## EXP-012b: reading the incident list through the API (GET /incidents, first 50 of 66, real data)

The user's own `/incidents` output (limit 50, newest first; 16 older incidents were not inspected) and `/health`
(random_forest loaded, 64,376 alerts, 66 incidents) confirm the API works end to end. Findings from the list:

1. **The 971 "false alarms" look like scan traffic with a BENIGN label.** One incident (id 12): source 172.16.0.1,
   971 alerts, 955 distinct destination ports on 2 hosts, all in a single minute, mean score 0.9999. The source is
   the same address as the labelled PortScan incident (id 14: 13,604 alerts, 996 ports). Probable explanation: label
   noise (scanning flows the benchmark labelled benign), not a model error. NOT confirmed; it needs the dataset
   documentation. Without those 971 the false alarms would be 116 (false-alarm rate about 0.0004) and precision about
   0.998 instead of 0.9831. This is a what-if; the reported EXP-002/009 numbers are NOT changed, because relabelling
   after seeing results would be biased.
2. **The Bot alerts are one story split into six incidents.** Five internal hosts (192.168.10.5, .8, .9, .14, .15)
   each contacted 205.174.165.73:8080 between about 10:51 and 11:02 (6 to 13 alerts each; 13+7+7+13+6 = 46, equal to the 46
   Bot alerts in the "mixed" pattern), and 205.174.165.73 itself appears as a 28-alert port-scan-like incident
   (matching the 28 Bot alerts there). 46 + 28 = 74 = 25.3% of the 292 Bot flows, matching the Bot recall of 0.2534 in the validation per-class table printed by the EXP-009 run. Grouping only
   by source address splits "many hosts, one destination" into separate incidents. Planned fix: also group by
   destination (a fan-in view).
3. **False alarms cluster around a few external web servers.** Many low and medium incidents are different
   internal hosts (192.168.10.12, .16, .17, .19, .51) connecting to the same few addresses on port 80
   (for example 50.63.243.230, 72.167.239.239, 178.255.83.1). Probably benign browsing; the labels behind them were not
   checked per incident. Destination-based context would help an analyst (or the later agent) dismiss them.
4. **Timestamps have one-minute resolution**, so "duration 0 s" means "within the same minute" (all 13,604 PortScan
   alerts fall in one minute).
5. **Dates 2017-06-07 and 2017-07-07 both appear.** The benchmark was captured in July as far as I recall, so the
   June dates may come from a day/month swap in some source files. Chronological order is probably preserved (so the
   temporal split is probably unaffected) but this is NOT verified; check the per-file date ranges in
   `reports/eda_profile.json` before trusting calendar dates.

## EXP-013: campaigns on the real validation replay

Command: `python -m sentinel.service.replay --model-path models/random_forest.joblib --split val --reset` (same scoring
and incidents as EXP-012, reproduced exactly; the user's Phase 4 database was upgraded in place: "added
incidents.campaign_id"). Rules fixed before the run: shared-target and reverse-direction links, 300 s slack.

Result: 9 campaigns covering 25 of the 66 incidents (41 stand alone); 1,080 alerts are inside campaigns.

| Campaign | Incidents | Sources | Alerts | Real-attack share | Linked by | True labels |
|---:|---:|---:|---:|---:|---|---|
| 0 | 2 | 2 | 975 | 0.000 | reverse-direction | BENIGN 975 |
| 1 | 6 | 6 | 74 | 1.000 | reverse-direction, shared-target | Bot 74 |
| 2 | 2 | 2 | 2 | 0.000 | shared-target | BENIGN 2 |
| 3 | 2 | 2 | 2 | 0.000 | shared-target | BENIGN 2 |
| 4 | 2 | 2 | 4 | 0.000 | reverse-direction | BENIGN 4 |
| 5 | 2 | 2 | 8 | 0.000 | shared-target | BENIGN 8 |
| 6 | 3 | 3 | 3 | 0.000 | shared-target | BENIGN 3 |
| 7 | 2 | 2 | 4 | 0.000 | shared-target | BENIGN 4 |
| 8 | 4 | 4 | 8 | 0.250 | reverse-direction, shared-target | BENIGN 6, Infiltration 2 |

Observations:
1. **The Bot activity is now one campaign** (campaign 1: all six incidents, 74 alerts, 100% Bot). Expected, because the
   rules were designed after seeing this case (EXP-012b): this checks that the code does what was intended; it is not
   independent evidence.
2. **The fair test, wrong links, is mixed.** 7 of 9 campaigns are pure false alarms (15 incidents), so by COUNT most
   campaigns are noise. By SIZE they are small: campaigns 2-7 hold 23 alerts in total. Shared-target links through
   common destinations (probably popular web servers; not checked per campaign) look like the main cause.
3. **Campaign 0 (975 benign-labelled alerts)** very likely contains the 971-alert incident from 172.16.0.1 (the
   suspected mislabelled scan, EXP-012b) plus a 4-alert incident in the opposite direction. Which incident that is was
   not checked. Consistent with the label-noise hypothesis, not proof of it.
4. **Campaign 8 joins the 2 Infiltration alerts with 6 benign alerts from related hosts.** Possibly useful context
   around a rare attack, possibly coincidence: 2 alerts are an anecdote.
5. Practical reading: a campaign is a strong signal when it is large or made of strong incidents, and weak when it is
   two tiny incidents sharing a common server. Ranking campaigns by size would follow, but was NOT implemented or tested.
6. Limits: validation split with a threshold tuned on it, one dataset, rules and slack chosen by hand, labels used only
   for this evaluation.

## EXP-014: retrieval baseline, TF-IDF on the hand-written gold queries (real ATT&CK data)

Knowledge base: MITRE ATT&CK Enterprise v20.1 (modified 2026-11-05), 706 live techniques, 2,131 chunks (at most 900
characters). Run in Claude's workspace on the real downloaded file; the user's run should match exactly (deterministic).
Gold set: 14 hand-written queries covering 13 CIC-IDS2017 attack types (Infiltration has no single expected technique).
Relevance: label-to-technique mapping in `rag/evaluate.py`; all 30 technique IDs exist in v20.1.

| Embedder | hit@1 | hit@3 | hit@5 | hit@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| tfidf | 0.286 | 0.571 | 0.857 | 0.857 | 0.481 |

Rank of the first relevant technique per query: PortScan none / 2, DoS Hulk 1, slowloris 1, Slowhttptest 2, DDoS 3,
SSH-Patator 1, FTP-Patator 4, Web brute force 2, SQL injection none, XSS 5, Heartbleed 1, Bot 4 / 5.

Observations: (1) Keyword search fails when the query and the catalogue use different words: "one host probed hundreds
of TCP ports" did not retrieve Network Service Discovery at all (top result: Forced Authentication), and the SQL
injection description did not retrieve Exploit Public-Facing Application. (2) It works when words overlap ("failed SSH
logins ... passwords" -> Password Guessing first). (3) 14 queries is a small sample written by the same person who wrote
the relevance mapping (bias); differences of one or two queries (0.07 each) are noise.

Incident-shaped queries (shapes copied from the user's incidents 14 and 15, TF-IDF, top result): the port-scan incident ->
T1046 Network Service Discovery; the port-80 flood -> T1499.003 Application Exhaustion Flood. A hypothetical 890-alert
port-21 incident -> T1110 Brute Force. These are three examples, not an evaluation.

## EXP-015: MiniLM and hybrid vs TF-IDF (real ATT&CK v20.1, user's machine)

Both indexes built on the user's machine (2,131 chunks each; MiniLM model all-MiniLM-L6-v2 downloaded once). TF-IDF
numbers reproduced EXP-014 exactly. Decision rule fixed BEFORE the run: the API default is the embedder with the best
MRR@10 on the GOLD queries; incident results are reported but not used to choose.

**A. Gold queries (14, hand-written)**

| Embedder | hit@1 | hit@3 | hit@5 | hit@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| tfidf | 0.286 | 0.571 | 0.857 | 0.857 | 0.481 |
| minilm | 0.571 | 0.786 | 0.786 | 1.000 | 0.686 |
| hybrid | 0.643 | 0.714 | 1.000 | 1.000 | 0.746 |

MiniLM fixed what keywords could not: DoS Slowhttptest, DDoS, FTP-Patator, web brute force and XSS moved to rank 1
(TF-IDF ranks 2, 3, 4, 2, 5). But it ranked PortScan poorly (6 and 8; top result DNS Calculation) and SQL injection 7.
Hybrid kept most gains of both: PortScan 4 and 4, SQL injection 4, Heartbleed 1, every query relevant in the top 5.

**B. Real incidents (17 of 66 have a majority attack label with expected techniques)**

| Embedder | hit@1 | hit@3 | hit@5 | MRR@10 |
|---|---:|---:|---:|---:|
| tfidf | 0.706 | 0.765 | 0.824 | 0.747 |
| minilm | 0.118 | 0.235 | 0.353 | 0.206 |
| hybrid | 0.118 | 0.647 | 0.882 | 0.371 |

Per incident (rank of first relevant technique, tfidf / minilm / hybrid): FTP-Patator 1/4/2, SSH-Patator 1/2/1, slowloris
1/none/4, Slowhttptest 1/none/4, DoS Hulk 1/none/3, GoldenEye 1/none/4, web brute force none/none/none, XSS none/1/3,
SQL injection none/2/7, PortScan 1/1/1, DDoS 2/none/3, five Bot "mixed" incidents 1/none/3 each, Bot port-scan-like 5/4/4.

**Decision:** hybrid becomes the default (`SENTINEL_KNOWLEDGE_EMBEDDER=hybrid`, CLI default too), by the rule set
before the run. tfidf stays available.

Observations:
1. **The ranking reversed between the two tests.** On hand-written natural queries meaning-based search wins (MRR
   0.686 / 0.746 vs 0.481). On the system's own templated incident queries keywords win clearly (0.747 vs 0.206 / 0.371).
2. **Why TF-IDF wins on incidents (likely, partly untested):** the templates contain ATT&CK-style phrases ("exhaust its
   resources and deny service", "password guessing or brute-force") that TF-IDF matches word for word, and I checked
   three incident shapes against TF-IDF while writing the templates (EXP-014). So the incident test is biased toward
   TF-IDF. MiniLM appears to latch onto "suspicious connections to HTTP web on port 80" and returns Exploit
   Public-Facing Application for most web incidents.
3. **The incident test has far fewer independent cases than 17.** The queries come from about five templates: the
   five Bot "mixed" incidents get nearly identical queries, and seven port-80 incidents share one template. One
   template's success or failure moves the score by up to 0.4.
4. **Some incidents cannot be told apart from flow counts alone.** Web brute force and XSS incidents look like "many
   requests to port 80", so every method retrieves flood or web-exploit techniques; better queries need more evidence
   (for example HTTP paths), which the flow data does not have.
5. **Hybrid is a reasonable compromise for how context is used:** the API returns 5 techniques, and hybrid has the best
   hit@5 on both tests (1.000 gold, 0.882 incidents). Its weakness is the order inside those 5 on incidents (hit@1 0.118).
6. In Phase 6 the agent will write its own natural-language queries, which resemble the gold set more than the
   templates. That is an expectation, not a measurement.
7. Limits: 14 gold queries and about 5 incident templates; relevance mapping by judgement; same author for queries and
   mapping; one embedding model tried.

Possible next steps (not done, and choosing among them using these same queries would overfit): rewrite incident
templates in plainer language; rerank hybrid results; try a larger embedding model; write a gold set by someone else.

## EXP-016: offline rule-based agent on all 66 incidents (real replay database, free)

Command: `python -m sentinel.agent evaluate` (hybrid knowledge search). Labels (majority true label per incident) used
only for scoring. Model: fixed rules on pattern and alert count; techniques = top two retrieved for the incident query.

| Metric | Value |
|---|---:|
| Incidents / completed | 66 / 66 (17 attack, 49 benign by majority label) |
| Decisive (not "uncertain") | 0.742 |
| Accuracy when decisive | 0.878 |
| Attack incidents called malicious | 0.941 (16 of 17) |
| Benign incidents called malicious | 0.102 (5 of 49) |
| Benign incidents called benign | 0.551 (27 of 49; 17 left "uncertain") |
| Technique hit (attack incidents with expected techniques) | 0.176 (3 of 17) |

Details: the one missed attack is the SQL-injection incident 10 (one isolated alert, called benign by the "isolated and
low score" rule). The 5 benign incidents called malicious are 12, 18, 25, 55 and 60; incident 12 is the 971-alert
BENIGN-labelled scan from 172.16.0.1, as predicted before the run (suspected label noise, EXP-012b). Technique hits only
for FTP-Patator (2), SSH-Patator (3) and PortScan (14): consistent with EXP-015, where hybrid search on incident queries
put a relevant technique first for only 2 of 17 incidents; the offline agent cites just the top two.

Observation: the rules catch nearly all attack incidents, which says more about the benchmark (attacks form big,
obvious incidents) than about the rules. Their weak spots are many "uncertain" verdicts on small benign incidents and
poor technique naming.

## EXP-017 (partial): Groq-hosted LLM agent (openai/gpt-oss-120b, free tier)

Planned set: incidents 14, 15, 3, 2, 21, 64, 12, 10, 1, 38. Free-tier limits caused frequent HTTP 429 waits (handled by
retry). One standalone run and two evaluation runs completed before the third (incident 3) failed with a provider
error: the model emitted a tool call named "json", which Groq rejected (HTTP 400 tool_use_failed). That error ended the
evaluation; the code now hands such rejections back to the model as text and continues (fixed after this run).

| Run | Incident | Status | Verdict | Technique hit |
|---|---|---|---|---|
| single (`investigate 14`) | 14 PortScan | completed (6 turns, 5 tool calls) | uncertain, medium | T1595 Active Scanning (relevant) |
| evaluate | 14 PortScan | completed | likely_malicious | yes |
| evaluate | 15 DDoS | completed | likely_malicious | yes |
| evaluate | 3 SSH-Patator | error (provider rejected a tool call) | - | - |

Tokens: single run 19,881 in / 2,212 out; evaluation (2 incidents) 29,562 in / 4,436 out. Roughly 15,000-20,000 input
tokens per investigation, so a free daily token cap of the order of 200,000 allows only about 10 investigations a day.

Observations:
1. **Same incident, different verdicts.** Incident 14 was "uncertain" in one run and "likely_malicious" in the next.
   Language-model output varies between runs. Temperature is now set to 0 to reduce (not remove) this; any LLM evaluation
   needs repeated runs before differences mean anything.
2. **The LLM behaved differently from the rules in useful ways:** it explored on its own (find_related), chose Active
   Scanning (T1595, in the expected set) instead of the rules' Port Knocking, raised an authorised internal scan as a
   benign explanation, and asked sensible open questions. It proposed isolating the host and marked it as needing human
   approval.
3. **A guardrail gap:** a step labelled "notify" said "Update IDS/IPS signatures", which changes a system. The keyword
   check missed it (no listed verb). Regex guardrails miss rephrasings; noted, not fixed.
4. Two completed incidents are an anecdote, not an evaluation. Changes after this run: malformed tool calls are handed
   back instead of ending the run, temperature 0, smaller tool outputs (fewer tokens), evaluation continues past
   per-incident errors and stops only on a rate-limit cap.

## EXP-017 (completed): Groq LLM agent vs the rule-based baseline on the same 10 incidents

Part 2 command: `python -m sentinel.agent evaluate --llm groq --ids 3 2 21 64 12 10 1 38 --tag part2` (after the
robustness fixes: temperature 0, smaller tool outputs). Incidents 14 and 15 come from part 1 (before the fixes), so the
two parts ran under slightly different settings. One run per incident. Baseline numbers are the same incidents taken from
EXP-016.

| Incident (majority label) | Rules: verdict / technique hit | Groq: verdict / technique hit |
|---|---|---|
| 14 PortScan | malicious / yes | malicious / yes |
| 15 DDoS | malicious / no | malicious / yes |
| 3 SSH-Patator | malicious / yes | malicious / yes |
| 2 FTP-Patator | malicious / yes | malicious / yes |
| 21 Bot | malicious / no | malicious / no |
| 64 Bot | malicious / no | malicious / no |
| 10 SQL injection (1 alert) | benign (wrong) / no | uncertain / no |
| 12 BENIGN label (suspected mislabelled scan) | malicious | malicious |
| 1 BENIGN | benign (right) | uncertain |
| 38 BENIGN | uncertain | uncertain |

| Summary (10 incidents: 7 attack, 3 benign) | Rules | Groq |
|---|---:|---:|
| Attack incidents called malicious | 6 / 7 | 6 / 7 |
| Benign incidents called benign | 1 / 3 | 0 / 3 |
| Benign incidents called malicious | 1 / 3 (incident 12) | 1 / 3 (incident 12) |
| Technique hit (attack incidents) | 3 / 7 | 4 / 7 |
| Wrong decisive verdicts (excluding suspected label noise in 12) | 1 (SQL injection called benign) | 0 |
| Input / output tokens | 0 | 170,762 / 23,375 (about 17,000 in per incident) |
| Wall time | seconds | about 14 minutes for 8 incidents (free-tier rate-limit waits) |

Observations:
1. **No clear winner on verdicts.** Both caught 6 of 7 attack incidents and both called the suspected mislabelled scan
   malicious. The differences are single incidents: Groq named the DDoS technique, and it said "uncertain" where the
   rules made one wrong call (SQL injection) and one right call (incident 1). With 10 incidents and one run each,
   one-incident differences are noise.
2. **Groq is more cautious:** it never called anything benign (3 "uncertain" verdicts), which suits a system prompt that
   asks for calibration but means it does not reduce analyst workload on false alarms.
3. **Neither named a Bot technique** for incidents 21 and 64 (expected: application-layer or non-standard-port C2).
   The cited techniques were not recorded in this run; the evaluation now saves them per incident.
4. **The cost is real even when free:** about 17,000 input tokens and 1-2 minutes per investigation on the free tier.
   The rules are instant and deterministic.
5. What these metrics do NOT capture: the LLM's reports explain, raise benign explanations and ask useful questions
   (see the incident 14 report in part 1). That value needs human judgement to evaluate, which was not done.
6. Limits: 10 incidents, one run each, one free model, two parts under slightly different settings, labels from a
   benchmark with suspected noise.

**Decision:** keep the offline rule-based agent as the default (free, fast, repeatable). The LLM backends stay available
for richer narrative reports, with the caveat that, on this benchmark, they did not make better verdicts.

## Phase 6 conclusions
1. An agent that investigates with read-only tools and submits a checked, structured report works end to end with three
   backends (rules, free hosted LLM, local LLM) and an optional paid one.
2. Guardrails held: every accepted report cited only retrieved techniques and fetched incidents, and containment steps were
   flagged for human approval. One gap was found by reading output ("update IDS signatures" labelled notify).
3. On this benchmark a free LLM did not beat simple rules on verdicts (6/7 attacks each) and named techniques only slightly
   better (4/7 vs 3/7), at about 17,000 tokens and 1-2 minutes per incident.
4. LLM runs vary (incident 14: uncertain once, malicious once), so LLM evaluations need repeated runs.
5. Free tiers work for a demo but rate limits dominate the time spent.
