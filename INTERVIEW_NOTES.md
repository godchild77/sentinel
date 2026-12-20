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

## Phase 2B: anomaly detection, explainability, calibration

**Q: How does Isolation Forest score a point?** Random trees isolate points with random cuts. Short average path = suspicious. s = 2^(-E[h]/c(n)); near 1 anomaly, about 0.5 typical.
**Q: Why can it miss DDoS?** Floods are many and similar, so they are not "few and different".
**Q: What is a Shapley value?** A feature's average marginal contribution over all orders of adding features. Example: v(empty)=0.1, v(A)=0.5, v(B)=0.3, v(AB)=0.8 gives phi_A=0.45, phi_B=0.25, and 0.1+0.45+0.25=0.8.
**Q: What does SHAP give that feature importance does not?** Per-prediction reasons with direction, and a consistent additive decomposition; global importance is just their average magnitude.
**Q: Are SHAP values causal?** No. They describe the model, not the world; correlated features share credit.
**Q: What is calibration?** Whether a score of 0.8 means about 80% of such flows are attacks. Class weighting breaks it; ranking metrics (AUC) do not notice.
**Q: Why save the threshold and feature order with the model?** The API must score new events exactly as validated; column order or a different threshold would silently change behaviour.

## Phase 2B results: questions you can now answer with your own numbers
**Q: How did Isolation Forest do?** Best F1 0.66 (benign-only) vs 0.99 for trees. It flagged floods (DoS Hulk 99%) but missed PortScan (2%) and SSH-Patator (0%), because those look like ordinary small flows.
**Q: Why was fit-on-everything worse?** Attacks (17% of the data) contaminate "normal", so it flagged 35% of benign flows.
**Q: How much does a random split flatter the model?** For random forest, errors (1 - F1) were about 3.7x larger on the time-based split (0.0129 vs 0.0035).
**Q: You dropped the top features and the score barely moved. Does that mean they were unimportant?** No. Many packet-length features are correlated and the model switched to them. Importance in one fitted model is not necessity.
**Q: Is a score of 0.8 an 80% chance of attack?** Not for XGBoost here: scores between 0.1 and 0.9 were attacks under 2% of the time. Only the top bin (0.9-1.0) was mostly attacks. Hence a tuned threshold of 0.9858, and calibration if probabilities are needed.
**Q: Why might SHAP and built-in importance disagree?** Built-in (gain) importance measures split quality in training; mean |SHAP| measures average effect on predictions. Both depend on correlated features sharing credit.
**Q: What would you do before trusting this model?** Ablate suspected shortcuts (init_win_bytes, destination_port), evaluate once on the test split, and test on a second dataset.

## Phase 2 final results: your headline answers
**Q: What is your final result?** On the held-out test split (latest 15% of each class), random forest: precision 0.9983, recall 0.9674, F1 0.9826, PR-AUC 0.9981, with the threshold fixed on validation. XGBoost: F1 0.9563. Lab data from 2017, so not a real-network claim.
**Q: Why did the test F1 come out lower than validation although PR-AUC was higher?** The model ranks flows just as well or better (PR-AUC, ROC-AUC), but the threshold chosen on validation was too strict for the later test period, so recall dropped (RF 99.1% to 96.7%; XGBoost 98.8% to 91.7%). Likely a distribution shift over time (my hypothesis, not tested). Fix to try: choose thresholds on more recent data and monitor alert rates.
**Q: Why did you pick random forest as primary?** I decided before touching the test set: better Brier score (0.0168 vs 0.0426), same tuned F1, sensible default threshold. I reported XGBoost too and did not switch after seeing results.
**Q: Did you check for shortcut features?** Yes: dropped init_win_bytes_forward/backward and destination_port together; F1 moved by at most 0.0027. That says the scores don't depend on them, not that the dataset has no shortcuts.
**Q: What are the limits?** One synthetic lab dataset, rare classes with 2-36 examples, one seed, 300k training sample, no repeated runs.

## Phase 3 prep: autoencoder (design questions you can answer now; results come after EXP-010)
**Q: What is an autoencoder and how does it detect attacks?** A network trained to rebuild its input through a tiny middle layer. Trained only on normal flows, it rebuilds them well; flows unlike what it saw rebuild badly, so high reconstruction error flags them.
**Q: Why train on benign only?** If attacks are in the training data the network learns to rebuild them too (the same contamination problem Isolation Forest showed, where fitting on everything flagged 35% of benign flows). `autoencoder_all` exists to measure that.
**Q: Why might it beat Isolation Forest?** It learns relationships between features, not one feature at a time. (A hypothesis until EXP-010 shows it.)
**Q: Where could it fail?** Attacks that look like ordinary small flows (port scans, brute force) may rebuild fine. Also very rare data in training and a threshold that ages over time.
**Q: How did you prevent leakage?** Early-stopping holdout and the score scale come from train benign rows; the threshold is chosen on validation; the test set was already spent in EXP-009 and is not used for tuning.
**Q: Why clip inputs to +/-10?** Squared error is dominated by a handful of extreme flows; clipping keeps training stable. The value is a guess, flagged as such.
**Q: Why not SHAP here?** SHAP needs a model with a clear output per class; for an autoencoder the natural explanation is which features it failed to rebuild (`top_error_features`).

## Phase 3 results: your numbers
**Q: How did the autoencoder do?** Unsupervised, trained on benign flows only: PR-AUC 0.8142, ROC-AUC 0.9485, best F1 0.7375 at 1.0% false alarms (validation). Isolation Forest got PR-AUC 0.5549 and F1 0.6622 at 9.4% false alarms. Supervised random forest got F1 0.9871. So: better than Isolation Forest, far below supervised, and it needs no attack labels.
**Q: Which attacks does it catch or miss?** It flags DoS Hulk (97%) and PortScan (69%, which Isolation Forest missed) but catches none of SSH-Patator, Bot, FTP-Patator, web brute force or XSS. Isolation Forest looked better on DDoS and slow DoS, but only because it was run at 9.4% false alarms (see below).
**Q: What happened when you trained on all the data?** ROC-AUC 0.529, about random. Attacks in the training data get learned as normal. In practice you need a trusted clean baseline.
**Q: Why compare at the same false-alarm rate?** A detector that raises more alarms catches more attacks automatically. Fixing the false-alarm rate makes the comparison fair.
**Q: Anything suspicious in training?** The loss was still decreasing at the 30-epoch cap, so it is probably under-trained. And the default threshold (99th percentile of normal training errors) produced 13.7% alarms on later validation data, which hints at drift over time (hypothesis, untested).

## Phase 3 final answers
**Q: Autoencoder or Isolation Forest?** Compared at the same 1% false-alarm rate on validation: autoencoder recall 61% (precision 0.93), Isolation Forest recall 1.7%. The autoencoder is clearly better here, but both are far below supervised models (F1 0.74 vs 0.99), and both miss brute force, Bot and web attacks entirely.
**Q: Did you ever change a conclusion because of new evidence?** Yes. I first thought the two unsupervised detectors were complementary. That was because Isolation Forest was running at 9.4% false alarms. At equal false alarms it caught almost nothing, so I withdrew the claim and documented the correction.
**Q: Does a lower reconstruction loss mean a better detector?** No. Training longer cut the held-out reconstruction error (0.0119 to 0.0103) but PR-AUC fell from 0.81 to 0.78 and recall at 90% precision from 0.62 to 0.53. Probably because the network also learns to rebuild attacks (hypothesis, untested).
**Q: When would you use an unsupervised detector at all?** When there are no attack labels, or to catch unknown attack types a supervised model never saw. I have not yet tested the unknown-attack case: that would be an experiment where a supervised model is trained without one attack class and compared to the autoencoder on that class.
**Q: What did you not do?** No autoencoder result on the test split (it was spent on the supervised models), one seed, one dataset, no repeated runs.

## Phase 4 (design answers; real replay numbers come from EXP-012)
**Q: What is incident correlation?** Grouping alerts from the same source IP within 5 minutes into one incident, with counts of hosts and ports and a rule-based pattern name, so an analyst reads incidents instead of thousands of alerts.
**Q: Are the pattern names detections?** No. They are labels for reading, based on guessed thresholds. The detector only knows attack or not.
**Q: Why keep IPs out of the features?** A model can memorise lab addresses instead of behaviour. They sit in separate identity files used only for grouping.
**Q: How do you stop a misaligned identity file?** `--identity-only` re-creates the splits and compares every row's label with the existing feature file; any difference stops it.
**Q: How is the API hardened?** Optional API key (constant-time compare), batch limit, strict validation, validation errors that do not echo the input, no response-action endpoints.
**Q: What did testing find?** A NaN in a request caused a server error instead of a clean 422; fixed and covered by a test.
**Q: What is untested?** PostgreSQL (only SQLite was tested) and incremental correlation.
**Q: What did the real replay show?** On the validation split, 64,376 alerts (precision 0.9831, recall 0.9910) became 66 incidents; 13 of them hold 99.8% of the alerts. 48 incidents were pure false alarms but tiny. 971 of 1,087 false alarms were absorbed into port-scan-like incidents; inspection showed they come from the scanner's own address (955 ports in one minute), so they look like mislabelled scan traffic (not confirmed). "Isolated" incidents were 97.8% benign. The 975-to-1 compression is mostly a benchmark effect.
**Q: Weakness you found in your own grouping?** Pattern names are coarse (floods and brute force share one name) and grouping by source hides false alarms inside real incidents.
**Q: What did reading real incidents teach you?** Grouping only by source splits the Bot activity (five hosts contacting one address) into five incidents, so a destination-based view is needed; the 971 "false alarms" look like label noise; and many false alarms cluster on a few external web servers.

## Phase 4b: campaigns
**Q: Incident vs campaign?** An incident is alerts from one source close in time. A campaign links incidents from different sources that clearly belong together: same target at overlapping times, or traffic in both directions between them.
**Q: Why did you add it?** Reading real incidents showed one botnet (five infected hosts plus the outside server) split into six incidents.
**Q: How are links made transitive?** Union-find: each link joins two sets, so A-B and B-C puts A, B and C in one campaign.
**Q: Risk?** A popular website can link unrelated normal hosts. And because I designed the rules after seeing the Bot case, success on it is not independent evidence; the false-linking count is the fair test.
**Q: How did you change the database without breaking old data?** A small upgrade step adds new nullable columns to existing tables. For bigger changes I would use a migration tool (Alembic).
**Q: What happened on real data?** 9 campaigns from 25 of 66 incidents. The six Bot incidents became one campaign (100% Bot, 74 alerts), as designed. But 7 of 9 campaigns were made only of false alarms, mostly pairs of tiny incidents sharing a common server (23 alerts across six of them). So linking works for the case it was built for and adds small noise elsewhere; I reported both.

## Phase 5: RAG over MITRE ATT&CK
**Q: What is RAG?** Retrieval-Augmented Generation: before a language model answers, search a trusted knowledge base and give it the relevant passages, so the answer is grounded and citable. Phase 5 builds the retrieval half; Phase 6 adds generation.
**Q: Why ATT&CK?** Free, public, and the standard vocabulary for attacker techniques; each technique has a description, detection analytics and mitigations.
**Q: What is an embedding?** A list of numbers representing a text so that texts with similar meaning are close together. Similarity is the cosine of the angle between vectors.
**Q: TF-IDF vs MiniLM?** TF-IDF matches words, weighting rare words higher: fast and explainable but blind to synonyms. MiniLM is a small neural model that matches meaning. I measured both instead of assuming.
**Q: Your numbers?** TF-IDF baseline on 14 hand-written queries: right technique first 29% of the time, in the top 5 86%, MRR 0.48. It missed "probed hundreds of ports" vs "Network Service Discovery" because no words overlap. MiniLM: MRR 0.686; hybrid: 0.746 with every query's answer in the top 5. But on the system's own templated incident queries TF-IDF won (0.747 vs 0.371 hybrid), partly because I wrote the templates while testing them with TF-IDF.
**Q: Why chunk?** The neural model reads only about 256 word pieces; small chunks also make matches more precise. Each chunk repeats the technique name so it stands alone.
**Q: Why no vector database?** 2,100 chunks: exact search over all of them takes milliseconds. A vector DB with approximate search (HNSW) pays off at millions of vectors.
**Q: What is hybrid search?** Run keyword and meaning search, then fuse the rankings with Reciprocal Rank Fusion (sum of 1/(60+rank)); only ranks are used, so different score scales do not matter.
**Q: How do you avoid misleading the analyst?** Results are labelled as reference material, not evidence. Queries are built from behaviour, never labels. The retrieval quality is measured, and I said where the measurement is biased.
**Q: Security concern for later?** Retrieved text will go into an LLM prompt; it must be treated as data, not instructions (prompt injection).
**Q: Two evaluations disagreed. Which did you trust?** I had fixed the rule before running: choose by the hand-written gold queries, because the incident queries were written knowing the attack types and share templates (five Bot incidents get one query). So hybrid is the default. I still report the incident result, and hybrid has the best top-5 coverage on both tests (1.0 and 0.88), which matters because the API returns 5 techniques.
**Q: What can't retrieval fix?** Web brute force and XSS look like "many requests to port 80" in flow data, so every method suggests floods. Better context needs better evidence (for example HTTP logs), not a better search.

## Phase 6: the investigation agent
**Q: What does the agent do?** Given an incident, it gathers evidence through read-only tools (incident, alert statistics, campaign, related IPs, detector limits), searches ATT&CK with its own queries, and submits a structured report: verdict, confidence, evidence with references, techniques, recommended steps, open questions and caveats.
**Q: What is an agent, technically?** A language model in a loop: it chooses a tool, my code runs it and returns the result, and it decides again, until it submits the report or runs out of steps.
**Q: Why LangGraph?** The workflow is an explicit graph (agent <-> tools, with three exits), so states, budget and retries are clear and testable, and a human-approval step can be added as a node.
**Q: How do you stop hallucination?** The report is checked before it is accepted: techniques must have come back from a knowledge search in this run, cited incidents and alerts must have been fetched, and the schema is enforced. A failed check goes back to the model as an error, with one retry. This checks grounding, not truth.
**Q: How do you keep it safe?** No tool can change anything. Containment steps must be flagged as needing human approval. The report may not claim actions were taken. Tool output and ATT&CK text are treated as data (prompt injection). The real defence is the read-only tools, not the prompt.
**Q: Could the agent cheat with labels?** No: the tools never select the label columns, and a test checks every tool output for them.
**Q: Cost control?** Free offline mode by default; Claude needs an explicit --allow-paid flag and a key in the environment; step budget (8 turns), output-token cap, truncated tool results, token counts recorded per run.
**Q: Why an offline rule-based mode?** It runs the full pipeline and tests for free, and it is the baseline: if the LLM cannot beat simple rules on the same evidence, it is not adding value.
**Q: Does it depend on one AI vendor?** No. The agent talks to a small client interface. There are four backends: offline rules, a local open model through Ollama, hosted free tiers (Groq, OpenRouter) through the OpenAI-compatible format, and Claude. Swapping is one flag. A local model also keeps security data on the machine.
**Q: Results so far?** Rule-based baseline on all 66 incidents: 16 of 17 attack incidents called malicious, 5 of 49 benign ones called malicious (one is the suspected mislabelled scan), 17 left uncertain, techniques right for only 3 of 17. On the same 10 incidents, Groq's free model (gpt-oss-120b) and the rules both caught 6 of 7 attacks; Groq named techniques slightly better (4/7 vs 3/7), never called anything benign, and used about 17,000 tokens and 1-2 minutes per incident.
**Q: What surprised you with the LLM?** The same incident got "uncertain" in one run and "likely malicious" in the next, so I set temperature to 0 and treat LLM results as needing repeated runs. A free model also produced a malformed tool call that the provider rejected; the agent now hands that back to the model instead of crashing.
**Q: A guardrail failure you found?** A step labelled "notify" said "update IDS/IPS signatures", a system change my keyword check missed. Regex guardrails miss rephrasings; the real safety is that the agent has no tool that can change anything.
**Q: So is the LLM worth it?** Not for verdicts on this benchmark: simple rules matched it. Its value is the written investigation (benign explanations, open questions), which my metrics do not measure. I kept the free rule-based agent as the default and the LLM as an option, and I would need repeated runs and human review of reports before claiming more.

