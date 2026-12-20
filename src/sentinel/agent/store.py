"""Save and read agent runs (the investigations table)."""
from __future__ import annotations

import json

from sentinel.service.db import Investigation

MAX_TRACE_CHARS = 200_000


def save_investigation(session, result: dict) -> int:
    rep = result.get("report") or {}
    trace = json.dumps({"tool_calls": result.get("tool_calls", []),
                        "transcript": result.get("transcript", [])}, default=str)
    row = Investigation(
        incident_id=result["incident_id"], llm=result.get("llm", "?"), model=result.get("model"),
        status=result["status"], verdict=rep.get("verdict"), confidence=rep.get("confidence"),
        steps=int(result.get("steps", 0)), tool_calls=len(result.get("tool_calls", [])),
        input_tokens=int(result.get("usage", {}).get("input_tokens", 0)),
        output_tokens=int(result.get("usage", {}).get("output_tokens", 0)),
        report_json=json.dumps(rep) if rep else None,
        problems_json=json.dumps(result.get("problems", [])),
        trace_json=trace[:MAX_TRACE_CHARS],
    )
    session.add(row)
    session.commit()
    return row.id


def investigation_dict(row: Investigation, with_trace: bool = False) -> dict:
    out = {c: getattr(row, c) for c in ("id", "incident_id", "created_at", "llm", "model",
                                        "status", "verdict", "confidence", "steps",
                                        "tool_calls", "input_tokens", "output_tokens")}
    out["report"] = json.loads(row.report_json) if row.report_json else None
    out["problems"] = json.loads(row.problems_json or "[]")
    if with_trace:
        out["trace"] = json.loads(row.trace_json or "{}") if row.trace_json.startswith("{") \
            else {"truncated": True}
    return out
