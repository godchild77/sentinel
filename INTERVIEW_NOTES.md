# Interview Notes

**Q: What is data leakage? Give two ways it happens in this project.**
A: Information from outside the training set influences training/evaluation. (1) Duplicate flows in
both train and test; (2) fitting scaler/imputer on all data before splitting.

**Q: Why a temporal split instead of random for network data?**
A: Flows from one attack burst are near-identical; random splitting puts siblings on both sides and
inflates scores. Temporal respects "train on past, predict future".

**Q: Why one saved pipeline for training and serving?**
A: Same transforms at inference prevents train/serve skew.

**Q: Why can a 99% benchmark score still be useless?**
A: Synthetic lab traffic, label noise, shortcut features (ports/IPs), and a distribution shift in production.

## Phase 2A: metrics and baselines

**Q: Why is accuracy misleading here?**
A: About 83% of cleaned flows are benign, so "always benign" gets ~83% accuracy and catches no attack.

**Q: Define precision and recall for a detector.**
A: Precision = real attacks among alarms (TP/(TP+FP)). Recall = attacks caught among all attacks (TP/(TP+FN)).

**Q: What does ROC-AUC mean?**
A: The chance that a random attack gets a higher score than a random benign flow.

**Q: Why PR-AUC when attacks are rare?**
A: ROC-AUC includes the huge benign class in its false-positive rate, so it can look great while precision is poor. PR-AUC focuses on the attack class.

**Q: How do you pick the decision threshold, and on which data?**
A: From the business need (e.g. precision >= 0.9, or best F1), chosen on validation, then frozen and applied to test once.

**Q: How do you handle class imbalance?**
A: Class weights (or scale_pos_weight): a missed attack costs more in the loss. Alternatives: resampling, SMOTE, threshold moving.

**Q: Why would a real deployment see worse precision than the benchmark?**
A: Real attacks are far rarer than 17% of traffic. Even a small false-positive rate on millions of benign flows gives many false alarms (base-rate effect).

**Q: Why include a dummy baseline?**
A: It sets the floor and shows that high accuracy can be meaningless.

**Q: Tell me about a data-quality problem you found.**
A: Two. (1) 288,602 comma-only rows became a fake "nan" attack class. (2) The hour histogram showed no
hours 13-17 but ~1.5M flows at hours 1-5: timestamps had no AM/PM, which would have scrambled my
time-based split. I fixed both in the loader and added regression tests.

**Q: XGBoost scored precision 0.74 at threshold 0.5 but F1 0.99 after tuning. Why?**
A: I weighted the attack class (scale_pos_weight), which pushes probabilities up, so 0.5 over-flags benign
traffic. The ranking quality (PR-AUC 0.99) was already good; moving the threshold, chosen on validation,
fixed the operating point without retraining.

**Q: Your model scores 0.99. Do you believe it?**
A: Not as a production claim. It is lab data, labels may be noisy, and the model leans on a few packet-size
features. I would ablate those features, check the test split once, and test on a second dataset (UNSW-NB15).

