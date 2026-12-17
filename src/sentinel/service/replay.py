"""Replay a prepared split through the whole Phase 4 system, as if it were live traffic.

    python -m sentinel.service.replay --model-path models/random_forest.joblib --split val

What it does:  score every flow -> keep the ones at or above the model's threshold as ALERTS ->
store them in the database -> group them into INCIDENTS -> print and save a report.

Why replay instead of live traffic? Benchmark data has ground-truth labels, so we can MEASURE how
good the grouping is (the labels are used only for that report, never for grouping).

Which split: use `val` (default). `test` is already spent on the model comparison (EXPERIMENTS
EXP-009) and is refused unless you pass --allow-test. Note the model threshold was tuned on val, so
alert counts on val are a little optimistic compared with fresh traffic.

Needs the identity files (IPs, timestamps). If missing, create them with:
    python -m sentinel.data.prepare --identity-only
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from sentinel.config import load_settings
from sentinel.data.schema import IS_ATTACK_COL, LABEL_COL
from sentinel.logging_setup import setup_logging
from sentinel.models.evaluation import compute_binary_metrics
from sentinel.service.correlation import (
    CorrelationConfig,
    assign_incidents,
    evaluate_campaigns,
    evaluate_incidents,
    link_campaigns,
    summarize_campaigns,
    summarize_incidents,
)
from sentinel.service.db import (
    alerts_frame,
    counts,
    init_db,
    insert_alerts,
    make_engine,
    make_session_factory,
    rebuild_incidents,
)
from sentinel.service.scoring import Scorer
from sentinel.service.settings import ServiceSettings

log = logging.getLogger(__name__)


def build_alerts(features: pd.DataFrame, identity: pd.DataFrame, scorer: Scorer,
                 max_rows: int = 0) -> tuple[pd.DataFrame, dict]:
    """Score prepared rows; return the alert table and an evaluation of the detector itself."""
    if len(features) != len(identity):
        raise ValueError(
            f"features ({len(features)}) and identity ({len(identity)}) differ in length; "
            "run: python -m sentinel.data.prepare --identity-only"
        )
    labels = features[LABEL_COL].to_numpy()
    is_attack = features[IS_ATTACK_COL].astype(int).to_numpy()
    scores = scorer.score_features(features.drop(columns=[LABEL_COL, IS_ATTACK_COL]))

    frame = pd.DataFrame({
        "ts": pd.to_datetime(identity["timestamp"]) if "timestamp" in identity else pd.NaT,
        "src_ip": identity.get("source_ip"),
        "src_port": identity.get("source_port"),
        "dst_ip": identity.get("destination_ip"),
        "dst_port": identity.get("destination_port"),
        "score": scores,
        "flow_ref": identity.get("flow_id"),
        "true_label": labels,
        "is_attack": is_attack.astype(bool),
    })
    if max_rows and max_rows < len(frame):
        frame = frame.sort_values("ts", kind="stable").head(max_rows)
    try:
        detector = compute_binary_metrics(frame["is_attack"].astype(int).to_numpy(),
                                          frame["score"].to_numpy(), scorer.threshold)
    except ValueError:  # a short window can hold only one class; metrics need both
        detector = {"note": "metrics need both benign and attack flows in the replayed window"}
    alerts = frame[frame["score"] >= scorer.threshold].copy()
    alerts["threshold"] = scorer.threshold
    alerts["model_name"] = scorer.name
    return alerts.reset_index(drop=True), {"flows_scored": int(len(frame)), **detector}


def run_replay(model_path: Path, processed_dir: Path, split: str, db_url: str,
               max_rows: int = 0, reset: bool = False, cfg: CorrelationConfig | None = None,
               report_path: Path | None = None) -> dict:
    cfg = cfg or CorrelationConfig()
    feat_path = processed_dir / f"{split}.parquet"
    id_path = processed_dir / f"{split}_identity.parquet"
    if not id_path.exists():
        raise FileNotFoundError(
            f"{id_path} not found. Create it with:  "
            "python -m sentinel.data.prepare --identity-only"
        )
    scorer = Scorer.load(model_path, None)
    features = pd.read_parquet(feat_path)
    identity = pd.read_parquet(id_path)
    alerts, detector = build_alerts(features, identity, scorer, max_rows)
    log.info("%d flows scored, %d alerts at threshold %.4f", detector["flows_scored"],
             len(alerts), scorer.threshold)

    engine = make_engine(db_url)
    init_db(engine)
    factory = make_session_factory(engine)
    with factory() as session:
        existing = counts(session)
        if existing["alerts"] and not reset:
            raise RuntimeError(
                f"The database already holds {existing['alerts']} alerts. Re-run with --reset to "
                "start clean (this deletes all stored alerts and incidents)."
            )
        if reset:
            from sqlalchemy import delete

            from sentinel.service.db import Alert, Campaign, Incident

            session.execute(delete(Alert))
            session.execute(delete(Incident))
            session.execute(delete(Campaign))
            session.commit()
        insert_alerts(session, alerts)
        build = rebuild_incidents(session, cfg)
        stored = alerts_frame(session)
    keyed = assign_incidents(stored, cfg)
    incidents = summarize_incidents(keyed, cfg)
    linked, edges = link_campaigns(keyed, incidents, cfg)
    campaigns = summarize_campaigns(linked, edges)
    report = {
        "split": split, "model": scorer.name, "threshold": scorer.threshold,
        "database": ServiceSettings(database_url=db_url).safe_database_url(),
        "correlation_config": cfg.__dict__,
        "detector_on_replayed_flows": detector,
        "stored": build,
        "grouping_evaluation": evaluate_incidents(keyed, incidents, cfg),
        "campaign_evaluation": evaluate_campaigns(keyed, linked, campaigns),
        "severity_counts": incidents["severity"].value_counts().to_dict() if len(incidents) else {},
        "top_incidents": incidents.sort_values("alert_count", ascending=False).head(10)[
            ["src_ip", "first_seen", "alert_count", "distinct_dst_ips", "distinct_dst_ports",
             "pattern", "severity"]].astype(str).to_dict("records") if len(incidents) else [],
    }
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, default=str))
        log.info("Saved %s", report_path)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model-path", default="models/random_forest.joblib")
    ap.add_argument("--split", default="val", choices=["val", "train", "test"])
    ap.add_argument("--allow-test", action="store_true",
                    help="allow replaying the test split (already used in EXP-009)")
    ap.add_argument("--processed-dir", default=None)
    ap.add_argument("--db-url", default=None,
                    help="default: DATABASE_URL or sqlite:///data/sentinel.db")
    ap.add_argument("--max-rows", type=int, default=0,
                    help="replay only the earliest N flows; 0 = all")
    ap.add_argument("--reset", action="store_true", help="delete stored alerts/incidents first")
    ap.add_argument("--gap-seconds", type=float, default=300.0)
    args = ap.parse_args()
    if args.split == "test" and not args.allow_test:
        ap.error("the test split was already used in EXP-009; pass --allow-test to override")
    setup_logging()
    st = load_settings()
    pdir = Path(args.processed_dir) if args.processed_dir else st.resolve(st.data.processed_dir)
    db_url = args.db_url or ServiceSettings().database_url
    report = run_replay(Path(args.model_path), pdir, args.split, db_url, args.max_rows, args.reset,
                        CorrelationConfig(gap_seconds=args.gap_seconds),
                        st.resolve(Path("reports")) / f"replay_{args.split}.json")
    d, g = report["detector_on_replayed_flows"], report["grouping_evaluation"]
    print(f"\nReplay of {args.split} with {report['model']} (threshold {report['threshold']:.4f})")
    quality = (f"precision {d['precision']:.4f}  recall {d['recall']:.4f}"
               if "precision" in d else d.get("note", ""))
    print(f"  flows scored {d['flows_scored']}   alerts {report['stored']['alerts']}   {quality}")
    print(f"  incidents {g['incidents']}   alerts per incident {g['alerts_per_incident']}")
    for k in ("incidents_all_false_alarms", "incidents_at_least_90pct_real_attack",
              "incidents_mixed", "false_alarm_alerts", "real_attack_alerts"):
        if k in g:
            print(f"  {k}: {g[k]}")
    print("  severity:", report["severity_counts"])
    for pat, info in g.get("by_pattern", {}).items():
        print(f"  pattern {pat:<24} incidents {info['incidents']:>6}  alerts {info['alerts']:>7}  "
              f"real-attack share {info['real_attack_share']:.3f}")
        print(f"      top true labels: {info['top_true_labels']}")
    c = report["campaign_evaluation"]
    print(f"\n  campaigns {c['campaigns']}   "
          f"incidents in campaigns {c['incidents_in_campaigns']}   "
          f"incidents alone {c['incidents_alone']}")
    for k in ("campaigns_all_false_alarms", "campaigns_at_least_90pct_real_attack"):
        if k in c:
            print(f"  {k}: {c[k]}")
    for d in c.get("detail", []):
        print(f"  campaign {d['campaign_key']:>3}: {d['incidents']} incidents, "
              f"{d['sources']} sources, {d['alerts']} alerts, "
              f"real-attack share {d['real_attack_share']:.3f}, linked by {d['link_reasons']}")
        print(f"      top true labels: {d['top_true_labels']}")


if __name__ == "__main__":
    main()
