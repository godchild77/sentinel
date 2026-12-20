"""The agent's tools. ALL are read-only: none can change data, block anything or call outside.

Evaluation-only columns (alerts.true_label, alerts.is_attack) are NEVER selected here, so the
agent cannot see the answers. A test checks that no tool output contains them.

Each call records what the agent has seen (incidents, campaigns, alerts, technique IDs), so
report.validate_report() can check that the final report only cites things that were retrieved.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Any

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from sentinel.service.db import Alert, Campaign, Incident

MAX_RESULT_CHARS = 4000      # smaller results = fewer tokens (free tiers count tokens)
KNOWLEDGE_TEXT_CHARS = 450

DETECTOR_NOTES = [
    "Alerts come from a model trained on CIC-IDS2017, a 2017 lab dataset; behaviour on real "
    "networks is unknown.",
    "Scores rank flows; they are not calibrated probabilities (a 0.8 is not an 80% chance).",
    "Flow records hold counts, sizes and timing only: no payloads, URLs or user names.",
    "Incidents group alerts from one source IP with gaps under 5 minutes; campaigns link related "
    "incidents. Pattern names are rule-of-thumb labels, not detections.",
    "Known false-alarm sources in replay data: ordinary web browsing to a few popular servers.",
]

TOOL_SPECS: list[dict] = [
    {"name": "get_incident",
     "description": "Get one incident: source IP, time span, alert count, distinct targets, "
                    "pattern, severity, status, campaign id.",
     "input_schema": {"type": "object", "properties": {"incident_id": {"type": "integer"}},
                      "required": ["incident_id"]}},
    {"name": "get_alerts",
     "description": "Statistics of an incident's alerts (score range, ports, targets, timing) and "
                    "a small sample of alerts.",
     "input_schema": {"type": "object", "properties": {
         "incident_id": {"type": "integer"},
         "limit": {"type": "integer", "minimum": 1, "maximum": 20}},
         "required": ["incident_id"]}},
    {"name": "get_campaign",
     "description": "Get a campaign (group of related incidents from different sources) and a "
                    "summary of each member incident.",
     "input_schema": {"type": "object", "properties": {"campaign_id": {"type": "integer"}},
                      "required": ["campaign_id"]}},
    {"name": "find_related",
     "description": "Incidents where an IP address is the SOURCE, and incidents whose alerts "
                    "TARGET it.",
     "input_schema": {"type": "object", "properties": {"ip": {"type": "string",
                                                              "maxLength": 64}},
                      "required": ["ip"]}},
    {"name": "search_knowledge",
     "description": "Search MITRE ATT&CK for techniques matching a plain-English description "
                    "of behaviour. Only techniques returned here may be cited in the report.",
     "input_schema": {"type": "object", "properties": {
         "query": {"type": "string", "minLength": 3, "maxLength": 500},
         "k": {"type": "integer", "minimum": 1, "maximum": 5}},
         "required": ["query"]}},
    {"name": "get_detector_info",
     "description": "How the detector works and its known limits. Use it to judge confidence.",
     "input_schema": {"type": "object", "properties": {}}},
]


class ToolError(Exception):
    pass


def _iso(v):
    return v.isoformat() if hasattr(v, "isoformat") else v


class ToolBox:
    def __init__(self, session: Session, searcher=None):
        self.session = session
        self.searcher = searcher
        self.seen_refs: set[str] = set()
        self.seen_techniques: set[str] = set()
        self.calls: list[dict] = []

    # ---- dispatcher ---------------------------------------------------------------------
    def run(self, name: str, args: dict[str, Any]) -> str:
        fn = getattr(self, f"_t_{name}", None)
        if fn is None or name not in {t["name"] for t in TOOL_SPECS}:
            raise ToolError(f"unknown tool {name!r}")
        result = fn(**(args or {}))
        text = json.dumps(result, default=str)
        if len(text) > MAX_RESULT_CHARS:
            text = text[:MAX_RESULT_CHARS] + ' ..."(truncated)"'
        self.calls.append({"tool": name, "args": args, "chars": len(text)})
        return text

    # ---- tools --------------------------------------------------------------------------
    def _incident_dict(self, inc: Incident) -> dict:
        self.seen_refs.add(f"incident {inc.id}")
        if inc.campaign_id:
            self.seen_refs.add(f"campaign {inc.campaign_id}")
        return {"incident_id": inc.id, "src_ip": inc.src_ip, "first_seen": _iso(inc.first_seen),
                "last_seen": _iso(inc.last_seen), "duration_s": inc.duration_s,
                "alert_count": inc.alert_count, "distinct_dst_ips": inc.distinct_dst_ips,
                "distinct_dst_ports": inc.distinct_dst_ports,
                "max_score": round(inc.max_score, 4), "mean_score": round(inc.mean_score, 4),
                "top_target": inc.top_target, "top_target_share": inc.top_target_share,
                "pattern": inc.pattern, "severity": inc.severity, "status": inc.status,
                "campaign_id": inc.campaign_id}

    def _t_get_incident(self, incident_id: int) -> dict:
        inc = self.session.get(Incident, int(incident_id))
        if inc is None:
            raise ToolError(f"incident {incident_id} does not exist")
        return self._incident_dict(inc)

    def _t_get_alerts(self, incident_id: int, limit: int = 10) -> dict:
        limit = max(1, min(int(limit), 20))
        cols = (Alert.id, Alert.ts, Alert.src_ip, Alert.dst_ip, Alert.dst_port, Alert.score)
        rows = self.session.execute(
            select(*cols).where(Alert.incident_id == int(incident_id)).order_by(Alert.ts)
        ).all()
        if not rows:
            raise ToolError(f"incident {incident_id} has no alerts (or does not exist)")
        self.seen_refs.add(f"incident {int(incident_id)}")
        scores = [r.score for r in rows]
        ports = Counter(r.dst_port for r in rows)
        dsts = Counter(r.dst_ip for r in rows)
        minutes = Counter(r.ts.strftime("%Y-%m-%d %H:%M") for r in rows if r.ts)
        step = max(1, len(rows) // limit)
        sample = rows[::step][:limit]
        for r in sample:
            self.seen_refs.add(f"alert {r.id}")
        return {
            "incident_id": int(incident_id), "alerts": len(rows),
            "score": {"min": round(min(scores), 4), "mean": round(sum(scores) / len(scores), 4),
                      "max": round(max(scores), 4)},
            "first": _iso(rows[0].ts), "last": _iso(rows[-1].ts),
            "distinct_dst_ports": len(ports), "top_dst_ports": ports.most_common(10),
            "distinct_dst_ips": len(dsts), "top_dst_ips": dsts.most_common(5),
            "busiest_minutes": minutes.most_common(5),
            "sample": [{"alert_id": r.id, "ts": _iso(r.ts), "dst_ip": r.dst_ip,
                        "dst_port": r.dst_port, "score": round(r.score, 4)} for r in sample],
        }

    def _t_get_campaign(self, campaign_id: int) -> dict:
        camp = self.session.get(Campaign, int(campaign_id))
        if camp is None:
            raise ToolError(f"campaign {campaign_id} does not exist")
        self.seen_refs.add(f"campaign {camp.id}")
        members = self.session.scalars(
            select(Incident).where(Incident.campaign_id == camp.id).order_by(Incident.first_seen)
        ).all()
        return {"campaign_id": camp.id, "first_seen": _iso(camp.first_seen),
                "last_seen": _iso(camp.last_seen), "incident_count": camp.incident_count,
                "source_count": camp.source_count, "alert_count": camp.alert_count,
                "link_reasons": camp.link_reasons, "severity": camp.severity,
                "members": [self._incident_dict(m) for m in members[:15]]}

    def _t_find_related(self, ip: str) -> dict:
        ip = str(ip).strip()[:64]
        as_source = self.session.scalars(
            select(Incident).where(Incident.src_ip == ip).order_by(Incident.first_seen).limit(10)
        ).all()
        target_ids = self.session.scalars(
            select(Alert.incident_id).where(Alert.dst_ip == ip, Alert.incident_id.is_not(None))
            .group_by(Alert.incident_id).order_by(func.count().desc()).limit(10)
        ).all()
        as_target = self.session.scalars(
            select(Incident).where(or_(*[Incident.id == i for i in target_ids]))
        ).all() if target_ids else []
        return {"ip": ip, "incidents_from_ip": [self._incident_dict(i) for i in as_source],
                "incidents_targeting_ip": [self._incident_dict(i) for i in as_target]}

    def _t_search_knowledge(self, query: str, k: int = 5) -> dict:
        if self.searcher is None:
            raise ToolError("knowledge base not available; build it with python -m sentinel.rag")
        hits = self.searcher.search(str(query)[:500], max(1, min(int(k), 5)))
        for h in hits:
            self.seen_techniques.add(h.technique_id)
        return {"query": query, "notice": self.searcher.info.get("notice", ""),
                "results": [{"technique_id": h.technique_id, "name": h.name,
                             "tactics": h.tactics, "text": h.text[:KNOWLEDGE_TEXT_CHARS]}
                            for h in hits]}

    def _t_get_detector_info(self) -> dict:
        row = self.session.execute(
            select(Alert.model_name, Alert.threshold).limit(1)).first()
        return {"model": row.model_name if row else None,
                "alert_threshold": row.threshold if row else None, "notes": DETECTOR_NOTES}
