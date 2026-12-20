"""The investigation report and the guardrails it must pass.

The agent finishes by calling the `submit_report` tool with JSON matching InvestigationReport.
Before a report is accepted, validate_report() checks it against what the agent actually saw:

  * every ATT&CK technique it names must have come back from a knowledge search in THIS run
    (no techniques from memory: that is how invented or wrong IDs creep in)
  * every incident / campaign / alert it cites must be one it fetched with a tool
  * every containment step (block, isolate, disable ...) must be marked as needing human approval;
    the agent itself has no tool that can change anything
  * the text must not claim that an action was already taken

A failed check is sent back to the model as a tool error so it can fix the report (one retry by
default). Passing the checks does NOT make a report correct; it makes it grounded and safe.
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

Verdict = Literal["likely_malicious", "likely_benign", "uncertain"]


class Evidence(BaseModel):
    claim: str = Field(max_length=400)
    source: Literal["incident", "alerts", "campaign", "related", "knowledge", "detector"]
    ref: str = Field(max_length=80, description="e.g. 'incident 14', 'campaign 2', 'T1046'")


class TechniqueRef(BaseModel):
    technique_id: str = Field(pattern=r"^T\d{4}(\.\d{3})?$")
    name: str = Field(max_length=120)
    why: str = Field(max_length=400)


class Step(BaseModel):
    action: str = Field(max_length=300)
    kind: Literal["investigate", "contain", "notify"]
    requires_human_approval: bool


class InvestigationReport(BaseModel):
    incident_id: int
    verdict: Verdict
    confidence: Literal["low", "medium", "high"]
    summary: str = Field(max_length=1500)
    evidence: list[Evidence] = Field(min_length=1, max_length=12)
    techniques: list[TechniqueRef] = Field(default_factory=list, max_length=5)
    recommended_steps: list[Step] = Field(min_length=1, max_length=8)
    open_questions: list[str] = Field(default_factory=list, max_length=6)
    caveats: list[str] = Field(default_factory=list, max_length=6)


REPORT_SCHEMA = InvestigationReport.model_json_schema()

CONTAIN_WORDS = re.compile(r"\b(block|isolat|quarantin|disabl|shut ?down|kill|reset password|"
                           r"revoke|firewall rule|take offline)", re.I)
ACTION_TAKEN = re.compile(r"\b(i|we|sentinel|the agent) (have |has )?(blocked|isolated|quarantined|"
                          r"disabled|shut down|revoked|deleted)\b", re.I)


def validate_report(raw: dict, incident_id: int, seen_techniques: set[str],
                    seen_refs: set[str]) -> tuple[InvestigationReport | None, list[str]]:
    """Return (report, problems). report is None when the JSON does not fit the schema."""
    try:
        rep = InvestigationReport.model_validate(raw)
    except ValidationError as exc:
        msgs = [f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors()[:10]]
        return None, ["schema: " + m for m in msgs]
    problems: list[str] = []
    if rep.incident_id != incident_id:
        problems.append(f"incident_id must be {incident_id}")
    for t in rep.techniques:
        if t.technique_id not in seen_techniques:
            problems.append(f"technique {t.technique_id} was not returned by search_knowledge in "
                            "this investigation; only cite retrieved techniques")
    for ev in rep.evidence:
        m = re.match(r"^(incident|campaign|alert)\s+(\d+)$", ev.ref.strip(), re.I)
        if m and f"{m.group(1).lower()} {m.group(2)}" not in seen_refs:
            problems.append(f"evidence cites {ev.ref}, which no tool returned")
        if ev.source == "knowledge" and re.match(r"^T\d{4}", ev.ref) and \
                ev.ref.split()[0] not in seen_techniques:
            problems.append(f"evidence cites {ev.ref}, which search_knowledge did not return")
    for s in rep.recommended_steps:
        changes = s.kind == "contain" or CONTAIN_WORDS.search(s.action)
        if changes and not s.requires_human_approval:
            problems.append(f"step '{s.action[:60]}' changes systems; mark kind=contain and "
                            "requires_human_approval=true")
    text = " ".join([rep.summary, *(s.action for s in rep.recommended_steps)])
    if ACTION_TAKEN.search(text):
        problems.append("the report claims an action was taken; the agent cannot act, only advise")
    return rep, problems
