# SENTINEL: the whole project in plain language (interview guide)

Everything below is true of this project. Numbers come from your own runs and are recorded in
EXPERIMENTS.md. Where something was not measured, it says so. Say the same in an interview.

## 1. The 30-second pitch

"SENTINEL is a defensive security analyst I built. It reads network connections, decides which ones
look like attacks, explains why, and groups the alerts into a short list of incidents an analyst can
read. I trained and compared several detectors on a public benchmark, CIC-IDS2017, and I was careful
about the things that usually make results look better than they are: leakage, the wrong kind of
split, and thresholds that do not carry over. It is defensive only: it never blocks anything."

## 2. The problem and the data

- A network sensor turns traffic into **flows**: one row per connection, with about 80 numbers (how many
  packets, how many bytes, how long, which flags). No message contents, just behaviour.
- **CIC-IDS2017** is a public lab dataset: a few days of normal traffic plus real attacks (DoS, DDoS, port
  scans, brute force, web attacks, bots). Each row is labelled BENIGN or the attack name.
- You used the version that also has IPs and timestamps, because incident grouping needs them.
- It is **synthetic lab data from 2017**. A good score here does not prove it works on a real network.
  Say that before they do.

## 3. Phase by phase

### Phase 1: get the data clean and safe to learn from
What: load about 3.1 million rows, clean them, split them, and build one feature pipeline.
- 288,602 rows were blank lines that looked like a fake class; we found them in your EDA and removed them.
- Timestamps use a 12-hour clock with no AM or PM. We fixed that (hours 1-7 are afternoon), confirmed by your hour counts.
- Removed 306,848 duplicate rows. Attacks lost more (23.7% of attack rows vs 7.8% of benign), because
  attacks repeat themselves.
- Final: 2,521,028 flows, 16.9% attacks. Split 1,764,720 train, 378,154 validation, 378,154 test.
- **Split by time inside each class** (earlier flows train, later flows test), like real life: learn from
  the past, predict the future.
- **Leakage rules:** split before fitting anything; the feature pipeline learns only from train; labels and IPs
  are never model inputs; the threshold is chosen on validation; the test set is touched once.
Why it matters: most "99% accuracy" projects are leakage. Yours can explain exactly how it avoided that.

### Phase 2: supervised detectors (the ones that learn from labels)
What: dummy, logistic regression, random forest, XGBoost; then Isolation Forest, ablations, calibration, SHAP.
- A dummy that always says "benign" gets 83% accuracy. **Accuracy is a trap** when attacks are the minority.
  We use precision (alerts that are real), recall (attacks caught), F1, PR-AUC and false-alarm rate.
- Random forest on validation: precision 0.9831, recall 0.9910, F1 0.9871.
- **Final honest result (test split, scored once, threshold fixed from validation):** random forest F1 0.9826
  (precision 0.9983, recall 0.9674); XGBoost F1 0.9563. The test ranking quality was as good as validation, but
  recall dropped because the validation threshold was too strict for later traffic. A fixed threshold ages.
- A random split flatters the model: random forest made about 3.7 times more errors on the time-based split.
- XGBoost scores are not probabilities (a 0.8 is not an 80% chance); random forest is better calibrated.
- SHAP showed which features pushed each decision. We dropped the three top features (`init_win_bytes_*`,
  `destination_port`) and F1 moved by at most 0.0027, so the models do not depend on them. That does not prove
  there are no shortcuts in the dataset.
Why it matters: shows you can evaluate honestly, explain a model, and say what you did not prove.

### Phase 3: an unsupervised detector (no attack labels)
What: Isolation Forest and a PyTorch autoencoder trained on normal traffic only.
- Autoencoder idea: squeeze a flow into 8 numbers and rebuild it. Normal flows rebuild well; unusual ones
  rebuild badly. The rebuild error is the anomaly score.
- At the same 1% false-alarm rate the autoencoder caught 61% of attacks (precision 0.93); Isolation Forest caught 1.7%.
  It is still far weaker than supervised (best F1 0.74 vs 0.99). It flags floods and scans (DoS Hulk 97%,
  PortScan 69%) and misses SSH brute force, Bot and web attacks.
- Trained on all rows (attacks included) it fell to a coin flip (ROC-AUC 0.53): it needs a clean baseline.
- **A mistake we caught:** at first Isolation Forest looked like it caught other attacks. That was because it ran at
  9.4% false alarms. At equal false alarms the claim disappeared. Always compare at the same false-alarm rate.
- Training longer lowered the reconstruction error but made detection worse (PR-AUC 0.81 to 0.78).
Why it matters: unsupervised methods are how you would catch attack types you have no labels for.

### Phase 4: make it a system (API, database, incidents)
What: a FastAPI service, a database, and incident correlation.
- **Scoring service:** takes raw flow features, applies the same saved feature pipeline used in training, runs
  the model, returns a score and an alert flag. Same pipeline in training and serving prevents train/serve skew.
- **Database:** alerts and incidents tables (SQLAlchemy). SQLite by default so it runs anywhere; PostgreSQL by
  setting one environment variable. Only the SQLite path was tested here.
- **Incident correlation:** alerts from the same source IP that arrive within 5 minutes of each other become one
  incident. Each incident gets plain statistics (how many alerts, hosts, ports) and a rule-of-thumb pattern name
  (port-scan-like, host-sweep-like, repeated-single-target) and a severity. These names are labels for reading, not
  detections: the detector only says attack or not. The thresholds are guesses.
- **Identity files:** IPs and timestamps are saved next to the features but never used as features (leakage).
  A check confirms every row lines up with the feature file.
- **Replay:** pushes the validation split through the whole system and measures the grouping with the labels
  (labels are used only for that report).
- **Safety:** optional API key, request size limits, validated input, no secrets in code, and no endpoint that
  blocks an address or touches a real system. An analyst can only mark an incident open, acknowledged or closed.
- **Status:** built and tested on synthetic data (81 tests), then replayed on your real validation split (EXP-012):
  - 378,154 flows scored, 64,376 alerts (precision 0.9831, recall 0.9910, the same as the offline result).
  - Those alerts became **66 incidents**. 99.8% of the alerts sit in just 13 incidents (port-scan-like and repeated-single-target).
  - 48 incidents were only false alarms, but they are tiny. Of 1,087 false-alarm alerts, 971 sit inside the
    three port-scan-like incidents. Reading the API output showed they come from the attacker's own address, 955 ports in one minute: they look like scan traffic
    labelled BENIGN (label noise), not a model error. Not confirmed, and I did not change the reported numbers.
  - The "isolated" incidents were 97.8% benign, a possible triage signal, but the one real alert there was an SQL injection,
    so hiding them would hide slow attacks.
  - The huge compression (about 975 alerts per incident) is mostly a benchmark artifact: few attackers, sustained floods.
  - **A weakness found by reading the API output:** five internal hosts talking to the same outside address in the same
    ten minutes (the Bot traffic) became five separate incidents, because I group only by source address. A destination-based
    view would join them. **Phase 4b** added campaigns: incidents from different sources are linked when they hit the same
    target at overlapping times or talk to each other in both directions. Result (EXP-013): the six Bot incidents became one
    campaign (expected, since I designed the rules after seeing them), but 7 of 9 campaigns were tiny groups of false alarms.

### Phase 5: knowledge retrieval (the "R" in RAG)
What: search the MITRE ATT&CK catalogue (706 attacker techniques) for the ones that match an incident.
- Each technique becomes text chunks (description, detection ideas, mitigations). Each chunk becomes a vector.
- Two ways to compare text: TF-IDF (shared keywords) and MiniLM (a small neural model that compares meaning), plus a
  hybrid that fuses both rankings.
- An incident is described in plain English from its behaviour ("one source connected to 996 ports in a minute"), never
  from labels, and that sentence is the search query.
- Measured on 14 hand-written queries (MRR, higher is better): TF-IDF 0.48, MiniLM 0.69, hybrid 0.75 (every query's
  answer in the top 5). On the system's own incident queries the order reversed (TF-IDF 0.75, hybrid 0.37), because the
  query templates use catalogue-like words and were checked against TF-IDF while being written. Rule fixed in advance:
  choose by the hand-written set, so hybrid is the default; both results are reported.
- API: `/incidents/{id}/context` returns matching techniques with the MITRE copyright notice and a reminder that these are
  reference material, not proof.

### Phase 6: the investigation agent
What: a language model in a loop that investigates an incident with tools and writes a report.
- Tools are read-only: incident, alert statistics, campaign, related IPs, ATT&CK search, detector limits. It can never
  block or change anything, and it never sees the true labels.
- Built as a LangGraph graph (agent <-> tools) with a step budget and three exits: completed, rejected, budget exceeded.
- The report is structured (verdict, confidence, evidence with references, techniques, steps) and checked before
  acceptance: only techniques it actually retrieved, only incidents it actually fetched, containment needs human
  approval, no "we blocked it" claims. A rejected report gets one retry.
- Two brains: a free offline rule-based version (also the baseline) and Claude (paid, opt-in with an explicit flag).
- Results on 10 real incidents: rules and a free Groq LLM both caught 6 of 7 attack incidents; the LLM named the attack
  technique slightly more often (4/7 vs 3/7) but never called anything benign, and cost about 17,000 tokens and 1-2
  minutes per incident. Honest conclusion: on this benchmark the LLM did not make better decisions; its value is the
  written explanation. Free also works: local Ollama or Groq instead of a paid API.

## 4. Questions they will ask, and short honest answers

1. **Why not just report accuracy?** 83% of the data is benign, so "always benign" scores 83%. Use precision, recall, PR-AUC.
2. **How did you avoid leakage?** Split first, fit on train only, no labels or IPs as features, deduplicate before splitting, threshold on validation, test once.
3. **Why a time-based split?** It mimics deploying a model on future traffic. A random split put near-identical flows on both sides.
4. **Your test F1 is lower than validation. Why?** Ranking stayed excellent but the threshold chosen on validation was too strict for the later period, so recall fell. Likely drift over time (my hypothesis, not tested). Fix: pick thresholds on recent data and monitor alert rates.
5. **Is 0.98 F1 realistic?** Not for a real network. It is lab data, one dataset, one seed.
6. **Why random forest as the main model?** Chosen before looking at the test set: better calibrated, same tuned F1.
7. **What did SHAP tell you?** Which features pushed each prediction. Built-in importance and SHAP disagreed, so say which one you mean.
8. **What is an autoencoder and why use it?** A network that rebuilds its input through a narrow middle; big rebuild error means unusual. Useful without attack labels.
9. **When would you use it over a supervised model?** When you lack labels or want to catch unseen attack types. I have not yet tested the unseen-attack case.
10. **What did you get wrong along the way?** Three data bugs (blank rows, AM/PM timestamps, a .gitignore that hid the source folder) and one wrong conclusion (the Isolation Forest comparison). All found and fixed.
11. **What is an incident?** A group of related alerts from one source in a short time window, so an analyst reads tens instead of thousands.
12. **How reliable are the pattern names?** Not very: they are rule-of-thumb labels with guessed thresholds. The replay report shows what each name actually contained.
13. **Weakness of grouping by source IP?** One shared address (NAT) can merge unrelated activity, and an attacker using many addresses gets split up.
14. **How is the API protected?** Optional key header compared in constant time, size limits, validated input, no secrets in code. For real use it needs HTTPS in front.
15. **Why SQLite and PostgreSQL?** Same code runs on both. SQLite gives zero-setup demos; PostgreSQL is the real deployment target. I only tested SQLite.
16. **What would you do with another month?** Test on a second dataset; try the unseen-attack experiment; incremental correlation; drift monitoring; the RAG and agent layers (Phases 5-6).
17. **What did the replay show?** 64,376 alerts became 66 incidents, nearly all alerts in 13 big ones. The detector reproduced its offline numbers through the whole system. Small incidents were mostly noise, but most false alarms were absorbed into the scan incidents. The compression is exaggerated by the benchmark. The pattern names are coarse: one name covered DoS Hulk, DDoS, FTP-Patator and slowloris.
18. **What is RAG and why add it?** Search trusted knowledge first, then let the language model answer from it, so explanations are grounded. I built and measured the search part first.
19. **How do you stop the agent from making things up?** Its report is checked against what it retrieved: only techniques returned by its own searches, only incidents it fetched. Failing reports go back with the reasons. That checks grounding, not truth.
20. **Is it safe?** Defensive only. It reads, scores, stores and groups. It cannot block, quarantine or change anything.

## 5. Things you must not claim

- That it works on real networks. (Lab data, 2017.)
- That the autoencoder or Isolation Forest was scored on the test split. (They were not.)
- That the pattern names are detections. (They are reading aids.)
- That PostgreSQL was tested. (Only SQLite was.)
- Any result you have not run. If you have not run the replay, say so.

## 6. Glossary

- **Flow:** one network connection summarised as numbers.
- **Precision / recall / F1:** how many alerts are real / how many attacks you caught / a blend of both.
- **PR-AUC, ROC-AUC:** how well scores rank attacks above normal flows, independent of the threshold.
- **False-alarm rate (FPR):** share of normal flows wrongly flagged.
- **Threshold:** the score above which a flow becomes an alert.
- **Leakage:** information from the future or the answer sneaking into training.
- **Calibration:** whether a score of 0.8 really means about 80%.
- **Drift:** traffic changing over time so old thresholds stop fitting.
- **Autoencoder:** a network that rebuilds its input; rebuild error is the anomaly score.
- **Incident:** a group of related alerts.
