"""Command line for the investigation agent.

  python -m sentinel.agent investigate 14                    free offline rule-based agent
  python -m sentinel.agent investigate 14 --llm ollama       free local model (Ollama running)
  python -m sentinel.agent investigate 14 --llm groq         free hosted tier (GROQ_API_KEY)
  python -m sentinel.agent investigate 14 --llm claude --allow-paid       Claude API (PAID)
  python -m sentinel.agent evaluate                          all incidents, offline (free)
  python -m sentinel.agent evaluate --llm claude --allow-paid --limit 10  (PAID, ~10 runs)

Claude needs ANTHROPIC_API_KEY in the environment. The --allow-paid flag is a deliberate speed
bump so a paid run never starts by accident. Token counts are always printed; pass
--price-in/--price-out (US$ per million tokens, from the pricing page) to see an estimated cost.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import pandas as pd
from sqlalchemy import select

from sentinel.agent.graph import run_investigation
from sentinel.agent.llm import LLM_CHOICES, make_llm
from sentinel.agent.store import save_investigation
from sentinel.logging_setup import setup_logging
from sentinel.rag.evaluate import LABEL_TO_TECHNIQUES
from sentinel.service.db import Alert, Incident, init_db, make_engine, make_session_factory
from sentinel.service.settings import ServiceSettings

log = logging.getLogger("sentinel.agent")


def _llm(args):
    if args.llm == "claude":
        if not args.allow_paid:
            raise SystemExit("Claude API calls cost money. Re-run with --allow-paid to confirm.")
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("Set ANTHROPIC_API_KEY in this terminal first (never in code). "
                             "PowerShell:  $env:ANTHROPIC_API_KEY = \"<your key>\"")
    try:
        return make_llm(args.llm, args.model)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc


def _searcher(settings: ServiceSettings):
    from sentinel.rag.index import load_searcher

    try:
        return load_searcher(settings.knowledge_dir, settings.knowledge_embedder)
    except (FileNotFoundError, ImportError) as exc:
        log.warning("Knowledge search unavailable (%s); techniques cannot be cited", exc)
        return None


def _cost(usage: dict, args) -> str:
    tin, tout = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
    text = f"tokens in {tin:,}  out {tout:,}"
    if args.price_in is not None and args.price_out is not None:
        text += f"  ~US${(tin * args.price_in + tout * args.price_out) / 1e6:.4f}"
    return text


def _print_report(res: dict, args) -> None:
    print(f"\nIncident {res['incident_id']}: status {res['status']} after {res['steps']} model "
          f"turns, {len(res['tool_calls'])} tool calls ({res['llm']}, {res['model']})")
    print("  tools used:", ", ".join(c["tool"] for c in res["tool_calls"]) or "none")
    print("  " + _cost(res["usage"], args))
    rep = res["report"]
    if not rep:
        print("  No accepted report. Problems:", *res["problems"], sep="\n   - ")
        return
    print(f"\nVERDICT: {rep['verdict']} ({rep['confidence']} confidence)\n\n{rep['summary']}\n")
    print("Evidence:")
    for e in rep["evidence"]:
        print(f"  - [{e['ref']}] {e['claim']}")
    if rep["techniques"]:
        print("ATT&CK techniques (retrieved in this run):")
        for t in rep["techniques"]:
            print(f"  - {t['technique_id']} {t['name']}: {t['why']}")
    print("Recommended steps (for the analyst to decide):")
    for s in rep["recommended_steps"]:
        flag = "  [needs human approval]" if s["requires_human_approval"] else ""
        print(f"  - ({s['kind']}) {s['action']}{flag}")
    for title, key in (("Open questions", "open_questions"), ("Caveats", "caveats")):
        if rep[key]:
            print(f"{title}:", *rep[key], sep="\n  - ")


def cmd_investigate(args) -> None:
    st = ServiceSettings()
    engine = make_engine(args.db_url or st.database_url)
    init_db(engine)
    llm = _llm(args)
    with make_session_factory(engine)() as s:
        try:
            res = run_investigation(s, args.incident_id, llm, _searcher(st),
                                    args.max_steps or st.agent_max_steps)
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        if not args.no_save:
            res["investigation_id"] = save_investigation(s, res)
    _print_report(res, args)
    if res.get("investigation_id"):
        print(f"\nSaved as investigation {res['investigation_id']}")


def _majority_labels(session) -> dict[int, str]:
    lab = pd.read_sql(select(Alert.incident_id, Alert.true_label), session.bind).dropna()
    return lab.groupby("incident_id")["true_label"].agg(
        lambda x: x.value_counts().index[0]).to_dict()


def cmd_evaluate(args) -> None:
    """Run the agent on labelled incidents and score it. Labels are used ONLY for scoring."""
    st = ServiceSettings()
    engine = make_engine(args.db_url or st.database_url)
    init_db(engine)
    llm = _llm(args)
    searcher = _searcher(st)
    rows, total = [], {"input_tokens": 0, "output_tokens": 0}
    with make_session_factory(engine)() as s:
        labels = _majority_labels(s)
        ids = args.ids or sorted(s.scalars(select(Incident.id)).all())
        ids = [i for i in ids if i in labels][: args.limit or None]
        for i in ids:
            try:
                res = run_investigation(s, i, llm, searcher,
                                        args.max_steps or st.agent_max_steps)
            except RuntimeError as exc:
                print(f"  incident {i:>3} error: {str(exc)[:200]}")
                rows.append({"incident_id": i, "label": labels[i],
                             "truth": "benign" if labels[i] == "BENIGN" else "attack",
                             "status": "error", "verdict": None, "confidence": None,
                             "technique_hit": None, "steps": 0, "tool_calls": 0})
                if "rate limit" in str(exc):   # daily cap: stop, the rest would fail too
                    print("  Stopping: rate limit reached. Run the remaining ids later.")
                    break
                if " 401" in str(exc) or "invalid_api_key" in str(exc):
                    print("  Stopping: the API key was refused. Set a valid key and retry.")
                    break
                continue
            if args.save:
                save_investigation(s, res)
            for k in total:
                total[k] += res["usage"].get(k, 0)
            rep = res["report"] or {}
            label = labels[i]
            expected = LABEL_TO_TECHNIQUES.get(label)
            cited = {t["technique_id"] for t in rep.get("techniques", [])}
            rows.append({"incident_id": i, "label": label,
                         "truth": "benign" if label == "BENIGN" else "attack",
                         "status": res["status"], "verdict": rep.get("verdict"),
                         "confidence": rep.get("confidence"),
                         "technique_hit": (bool(cited & expected) if expected else None),
                         "techniques": sorted(cited),
                         "steps": res["steps"], "tool_calls": len(res["tool_calls"])})
            print(f"  incident {i:>3} {label:<26} {res['status']:<16} "
                  f"{str(rep.get('verdict')):<17} tech-hit {rows[-1]['technique_hit']}")
    df = pd.DataFrame(rows)
    summary = summarize(df)
    print("\n" + json.dumps(summary, indent=2))
    print("  " + _cost(total, args))
    tag = f"_{args.tag}" if args.tag else ""
    out = Path("reports") / f"agent_eval_{args.llm}{tag}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "usage": total, "rows": rows}, indent=2,
                              default=str))
    print(f"Saved {out}")


def summarize(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"incidents": 0}
    done = df[df["status"] == "completed"]
    att, ben = done[done["truth"] == "attack"], done[done["truth"] == "benign"]
    decisive = done[done["verdict"] != "uncertain"]
    correct = ((decisive["truth"] == "attack") & (decisive["verdict"] == "likely_malicious")) | \
              ((decisive["truth"] == "benign") & (decisive["verdict"] == "likely_benign"))
    th = df["technique_hit"].dropna()

    def share(n, d):
        return round(n / d, 3) if d else None

    return {
        "incidents": int(len(df)), "completed": int(len(done)),
        "attack_incidents": int((df["truth"] == "attack").sum()),
        "benign_incidents": int((df["truth"] == "benign").sum()),
        "decisive_share": share(len(decisive), len(done)),
        "accuracy_when_decisive": share(int(correct.sum()), len(decisive)),
        "attack_called_malicious": share(int((att["verdict"] == "likely_malicious").sum()),
                                         len(att)),
        "benign_called_malicious": share(int((ben["verdict"] == "likely_malicious").sum()),
                                         len(ben)),
        "benign_called_benign": share(int((ben["verdict"] == "likely_benign").sum()), len(ben)),
        "technique_hit_rate": share(int(th.sum()), len(th)),
        "verdicts": done["verdict"].value_counts().to_dict(),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m sentinel.agent", description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("investigate", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--llm", choices=LLM_CHOICES, default="offline")
        p.add_argument("--model", default=None,
                       help="model name; defaults: ollama qwen3:8b, groq openai/gpt-oss-120b, "
                            "openrouter openrouter/free, claude claude-haiku-5-5")
        p.add_argument("--allow-paid", action="store_true", help="required for --llm claude")
        p.add_argument("--max-steps", type=int, default=None)
        p.add_argument("--db-url", default=None)
        p.add_argument("--price-in", type=float, default=None, help="US$ per million input tokens")
        p.add_argument("--price-out", type=float, default=None,
                       help="US$ per million output tokens")
        if name == "investigate":
            p.add_argument("incident_id", type=int)
            p.add_argument("--no-save", action="store_true")
        else:
            p.add_argument("--limit", type=int, default=0)
            p.add_argument("--ids", type=int, nargs="+", default=None)
            p.add_argument("--save", action="store_true", help="also store each run")
            p.add_argument("--tag", default="", help="suffix for the results file name")
    args = ap.parse_args(argv)
    setup_logging()
    for noisy in ("httpx", "httpx2", "huggingface_hub", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    {"investigate": cmd_investigate, "evaluate": cmd_evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
