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
