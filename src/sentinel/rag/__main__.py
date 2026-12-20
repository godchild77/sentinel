"""Command line for the knowledge layer.

  python -m sentinel.rag fetch                          download ATT&CK (about 55 MB) once
  python -m sentinel.rag build --embedder tfidf         keyword index (seconds, no download)
  python -m sentinel.rag build --embedder minilm        meaning index (downloads a 90 MB model once)
  python -m sentinel.rag search "many failed ssh logins"          (default: hybrid)
  python -m sentinel.rag evaluate --embedders tfidf minilm hybrid
  python -m sentinel.rag evaluate-incidents --embedders tfidf minilm hybrid
  python -m sentinel.rag explain-incident 14 --embedder hybrid

Files live in data/knowledge/ (git-ignored), or SENTINEL_KNOWLEDGE_DIR.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import pandas as pd
from sqlalchemy import select

from sentinel.logging_setup import setup_logging
from sentinel.rag.attack import ATTACK_URL, chunk_techniques, fetch_attack, parse_bundle
from sentinel.rag.evaluate import GOLD_QUERIES, LABEL_TO_TECHNIQUES, evaluate_queries, score_ranks
from sentinel.rag.index import build_index, load_searcher
from sentinel.rag.queries import incident_query

log = logging.getLogger("sentinel.rag")


def knowledge_dir() -> Path:
    return Path(os.environ.get("SENTINEL_KNOWLEDGE_DIR", "data/knowledge"))


def _bundle_path(args) -> Path:
    return Path(args.source) if getattr(args, "source", None) else knowledge_dir() / \
        "enterprise-attack.json"


def cmd_fetch(args) -> None:
    fetch_attack(_bundle_path(args), args.url)


def cmd_build(args) -> None:
    src = _bundle_path(args)
    if not src.exists():
        raise SystemExit(f"{src} not found. Run first:  python -m sentinel.rag fetch")
    techniques, info = parse_bundle(src)
    chunks = chunk_techniques(techniques, args.max_chars)
    names = ["tfidf", "minilm"] if args.embedder == "all" else [args.embedder]
    for name in names:
        idx = build_index(chunks, name, {**info, "max_chars": args.max_chars})
        idx.save(knowledge_dir() / f"index_{name}")
    print(f"ATT&CK {info['attack_version']}: {info['techniques']} techniques, {len(chunks)} chunks")


def _print_hits(hits) -> None:
    for h in hits:
        print(f"  {h.rank}. {h.technique_id} {h.name}  [{h.tactics}]  score {h.score}")


def cmd_search(args) -> None:
    searcher = load_searcher(knowledge_dir(), args.embedder)
    _print_hits(searcher.search(args.query, args.k))
    print(f"\n  {searcher.info.get('notice', '')}")


def cmd_evaluate(args) -> None:
    out = {}
    print(f"\nGold queries ({len(GOLD_QUERIES)}, hand-written): first relevant technique in top k")
    print(f"  {'embedder':<10}{'hit@1':>7}{'hit@3':>7}{'hit@5':>7}{'hit@10':>8}{'mrr@10':>8}")
    for name in args.embedders:
        r = evaluate_queries(load_searcher(knowledge_dir(), name), GOLD_QUERIES)
        out[name] = r
        print(f"  {name:<10}{r['hit@1']:>7}{r['hit@3']:>7}{r['hit@5']:>7}{r['hit@10']:>8}"
              f"{r['mrr@10']:>8}")
    if args.show_queries:
        for name in args.embedders:
            print(f"\n  {name}: rank of first relevant | label | top result")
            for row in out[name]["rows"]:
                print(f"    {row['first_relevant_rank']!s:>4} | {row['label']:<26} | "
                      f"{row['top3'][0]}")
    _save(out, "rag_eval.json")


def _incident_table(db_url: str) -> pd.DataFrame:
    """Incidents plus the majority TRUE label of their alerts (evaluation only)."""
    from sentinel.service.db import Alert, Incident, make_engine, make_session_factory

    factory = make_session_factory(make_engine(db_url))
    with factory() as s:
        inc = pd.read_sql(select(Incident), s.bind)
        lab = pd.read_sql(select(Alert.incident_id, Alert.true_label), s.bind)
    major = (lab.dropna().groupby("incident_id")["true_label"]
             .agg(lambda x: x.value_counts().index[0]))
    return inc.merge(major.rename("majority_label"), left_on="id", right_index=True, how="left")


def cmd_evaluate_incidents(args) -> None:
    from sentinel.service.settings import ServiceSettings

    db_url = args.db_url or ServiceSettings().database_url
    inc = _incident_table(db_url)
    usable = inc[inc["majority_label"].isin(LABEL_TO_TECHNIQUES)]
    print(f"\n{len(inc)} incidents; {len(usable)} have a majority attack label with expected "
          f"techniques (BENIGN and Infiltration skipped)")
    out = {}
    for name in args.embedders:
        searcher = load_searcher(knowledge_dir(), name)
        rows, ranks = [], []
        for r in usable.itertuples(index=False):
            q = incident_query(r._asdict())
            hits = searcher.search(q, 10)
            rel = LABEL_TO_TECHNIQUES[r.majority_label]
            rank = next((h.rank for h in hits if h.technique_id in rel), None)
            ranks.append(rank)
            rows.append({"incident_id": int(r.id), "label": r.majority_label, "pattern": r.pattern,
                         "alerts": int(r.alert_count), "first_relevant_rank": rank,
                         "top1": f"{hits[0].technique_id} {hits[0].name}", "query": q})
        out[name] = {**score_ranks(ranks), "rows": rows}
        s = out[name]
        print(f"  {name:<10} hit@1 {s.get('hit@1')}  hit@3 {s.get('hit@3')}  hit@5 {s.get('hit@5')}"
              f"  mrr@10 {s.get('mrr@10')}")
        for row in rows:
            print(f"    incident {row['incident_id']:>3} {row['label']:<18} {row['pattern']:<23} "
                  f"rank {row['first_relevant_rank']!s:>4}  top1 {row['top1']}")
    _save(out, "rag_incidents_eval.json")


def cmd_explain_incident(args) -> None:
    from sentinel.service.db import Incident, make_engine, make_session_factory
    from sentinel.service.settings import ServiceSettings

    factory = make_session_factory(make_engine(args.db_url or ServiceSettings().database_url))
    with factory() as s:
        inc = s.get(Incident, args.incident_id)
        if inc is None:
            raise SystemExit(f"Incident {args.incident_id} not found")
        row = {c.name: getattr(inc, c.name) for c in Incident.__table__.columns}
    q = incident_query(row)
    print(f"Incident {args.incident_id}: {row['summary']}\nQuery: {q}\n")
    searcher = load_searcher(knowledge_dir(), args.embedder)
    _print_hits(searcher.search(q, args.k))
    print(f"\n  {searcher.info.get('notice', '')}")


def _save(obj: dict, name: str) -> None:
    path = Path("reports") / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
    print(f"\nSaved {path}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m sentinel.rag", description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--url", default=ATTACK_URL)
    f.add_argument("--source", default=None, help="where to save the file")
    b = sub.add_parser("build")
    b.add_argument("--embedder", choices=["tfidf", "minilm", "all"], default="tfidf")
    b.add_argument("--source", default=None)
    b.add_argument("--max-chars", type=int, default=900)
    choices = ["tfidf", "minilm", "hybrid"]
    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("--embedder", choices=choices, default="hybrid")
    s.add_argument("-k", type=int, default=5)
    e = sub.add_parser("evaluate")
    e.add_argument("--embedders", nargs="+", choices=choices, default=["tfidf"])
    e.add_argument("--show-queries", action="store_true")
    ei = sub.add_parser("evaluate-incidents")
    ei.add_argument("--embedders", nargs="+", choices=choices, default=["tfidf"])
    ei.add_argument("--db-url", default=None)
    x = sub.add_parser("explain-incident")
    x.add_argument("incident_id", type=int)
    x.add_argument("--embedder", choices=choices, default="hybrid")
    x.add_argument("-k", type=int, default=5)
    x.add_argument("--db-url", default=None)
    args = ap.parse_args(argv)
    setup_logging()
    for noisy in ("httpx", "httpx2", "huggingface_hub", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)   # hide model-download chatter
    {"fetch": cmd_fetch, "build": cmd_build, "search": cmd_search, "evaluate": cmd_evaluate,
     "evaluate-incidents": cmd_evaluate_incidents,
     "explain-incident": cmd_explain_incident}[args.cmd](args)


if __name__ == "__main__":
    main()
