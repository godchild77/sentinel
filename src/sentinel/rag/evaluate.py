"""Measure retrieval quality. Without measurement, "the RAG works" is only an opinion.

Two tests:
1. GOLD queries: short descriptions of each attack type in CIC-IDS2017, written by hand, each
   with the ATT&CK techniques an analyst would accept as relevant.
2. INCIDENT queries: the queries the system actually builds from your real incidents. Relevance
   comes from the incident's majority ground-truth label (labels used ONLY for scoring, never for
   building queries).

Metrics (for each query, find the rank of the FIRST relevant technique in the results):
  hit@k  share of queries with a relevant technique in the top k
  MRR    mean of 1/rank (1 if first, 0.5 if second, ...; 0 if not in the top 10)

Honest limits: the gold set is small and both the queries and the relevance judgements were
written by the same person (bias); the label-to-technique mapping is a judgement call.
"""
from __future__ import annotations

import numpy as np

DOS = {"T1499", "T1499.001", "T1499.002", "T1499.003", "T1498", "T1498.001"}
BRUTE = {"T1110", "T1110.001", "T1110.003", "T1110.004"}
WEB_EXPLOIT = {"T1190"}

LABEL_TO_TECHNIQUES: dict[str, set[str]] = {
    "PortScan": {"T1046", "T1595", "T1595.001", "T1595.002"},
    "DoS Hulk": DOS, "DoS GoldenEye": DOS, "DoS slowloris": DOS, "DoS Slowhttptest": DOS,
    "DDoS": {"T1498", "T1498.001", "T1498.002", "T1499", "T1499.002"},
    "FTP - Patator": BRUTE, "SSH - Patator": BRUTE, "Web Attack - Brute Force": BRUTE,
    "Web Attack - Sql Injection": WEB_EXPLOIT,
    "Web Attack - XSS": WEB_EXPLOIT | {"T1189", "T1059.007"},
    "Heartbleed": WEB_EXPLOIT,
    "Bot": {"T1071", "T1071.001", "T1571", "T1095", "T1102"},
    # Infiltration and BENIGN have no single expected technique: skipped.
}

GOLD_QUERIES: list[tuple[str, str]] = [
    ("one host probed hundreds of TCP ports on a server within a minute", "PortScan"),
    ("sequential connection attempts to many ports to find which services are open", "PortScan"),
    ("huge number of HTTP requests to one web server making it unresponsive", "DoS Hulk"),
    ("slow partial HTTP requests keep the server's connections open until it runs out",
     "DoS slowloris"),
    ("very slow HTTP POST bodies tie up web server worker threads", "DoS Slowhttptest"),
    ("traffic flood from many machines overwhelms the network bandwidth of a target", "DDoS"),
    ("many failed SSH logins with different passwords from one address", "SSH - Patator"),
    ("repeated FTP authentication attempts trying a list of passwords", "FTP - Patator"),
    ("automated submissions of a website login form trying common passwords",
     "Web Attack - Brute Force"),
    ("crafted input in a web application parameter changes the database query",
     "Web Attack - Sql Injection"),
    ("malicious script injected into a page parameter of a public website", "Web Attack - XSS"),
    ("exploiting a bug in the TLS library of an internet-facing server to read its memory",
     "Heartbleed"),
    ("infected workstations regularly contact an external server over HTTP on port 8080 for "
     "instructions", "Bot"),
    ("hosts beacon to a remote controller using an unusual port", "Bot"),
]


def first_relevant_rank(hits, relevant: set[str]) -> int | None:
    for h in hits:
        if h.technique_id in relevant:
            return h.rank
    return None


def score_ranks(ranks: list[int | None]) -> dict:
    n = len(ranks)
    if n == 0:
        return {"queries": 0}
    r = np.array([x if x is not None else 0 for x in ranks])
    return {
        "queries": n,
        "hit@1": round(float(np.mean((r >= 1) & (r <= 1))), 3),
        "hit@3": round(float(np.mean((r >= 1) & (r <= 3))), 3),
        "hit@5": round(float(np.mean((r >= 1) & (r <= 5))), 3),
        "hit@10": round(float(np.mean((r >= 1) & (r <= 10))), 3),
        "mrr@10": round(float(np.mean([1 / x if 1 <= x <= 10 else 0 for x in r])), 3),
    }


def evaluate_queries(searcher, items: list[tuple[str, str]], k: int = 10) -> dict:
    """items: (query, label). Returns overall scores plus one row per query."""
    rows, ranks = [], []
    for query, label in items:
        relevant = LABEL_TO_TECHNIQUES.get(label)
        if not relevant:
            continue
        hits = searcher.search(query, k)
        rank = first_relevant_rank(hits, relevant)
        ranks.append(rank)
        rows.append({"query": query, "label": label, "first_relevant_rank": rank,
                     "top3": [f"{h.technique_id} {h.name}" for h in hits[:3]]})
    return {**score_ranks(ranks), "rows": rows}
