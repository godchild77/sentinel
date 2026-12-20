"""SENTINEL HTTP API (FastAPI).

Run locally:   uvicorn sentinel.api.main:app --reload        then open  http://127.0.0.1:8000/docs
(Settings come from environment variables, see sentinel/service/settings.py.)

Endpoints
  GET    /health                  is it up, is a model loaded, how many alerts/incidents
  POST   /score                   score raw flows; with ?store=true the alerts are saved
  GET    /alerts                  list alerts (filters: min_score, incident_id)
  GET    /incidents               list incidents (filters: status, severity, pattern)
  GET    /incidents/{id}          one incident with its alerts
  PATCH  /incidents/{id}          analyst sets status: open / acknowledged / closed
  POST   /incidents/rebuild       regroup all stored alerts into incidents and campaigns
  GET    /campaigns               list campaigns (groups of related incidents, Phase 4b)
  GET    /campaigns/{id}          one campaign with its incidents
  GET    /incidents/{id}/context  ATT&CK techniques that match the incident (Phase 5, retrieval)
  GET    /campaigns/{id}/context  same for a campaign
  POST   /knowledge/search        free-text search of the ATT&CK knowledge base
  POST   /incidents/{id}/investigate   run the agent (Phase 6) and store its report
  GET    /incidents/{id}/investigations  past agent runs for an incident
  GET    /investigations/{id}     one agent run (add ?trace=true for the tool calls)

Defensive only: this API reads, scores, stores and groups. It has no endpoint that blocks an
address, changes a firewall or touches any real system.

Security basics: optional API key (X-API-Key), request size limits, input validation (pydantic),
no passwords in logs or responses. For anything beyond a local demo, put it behind HTTPS and set
SENTINEL_API_KEY.
"""
import logging
import os
import secrets
from datetime import datetime
from typing import Annotated, Literal

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, IPvAnyAddress
from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from sentinel.rag.index import load_searcher
from sentinel.rag.queries import campaign_query, incident_query
from sentinel.service.correlation import CorrelationConfig
from sentinel.service.db import (
    Alert,
    Campaign,
    Incident,
    Investigation,
    counts,
    init_db,
    make_engine,
    make_session_factory,
    rebuild_incidents,
)
from sentinel.service.scoring import MissingFeaturesError, Scorer
from sentinel.service.settings import ServiceSettings

log = logging.getLogger(__name__)

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


# ---- request / response shapes ------------------------------------------------------------
class FlowIn(BaseModel):
    features: dict[str, FiniteFloat] = Field(min_length=1)
    timestamp: datetime | None = None
    source_ip: IPvAnyAddress | None = None
    destination_ip: IPvAnyAddress | None = None
    source_port: int | None = Field(None, ge=0, le=65535)
    destination_port: int | None = Field(None, ge=0, le=65535)
    flow_ref: str | None = Field(None, max_length=128)


class ScoreRequest(BaseModel):
    flows: list[FlowIn] = Field(min_length=1, max_length=5000)


class ScoreResult(BaseModel):
    score: float
    is_alert: bool
    alert_id: int | None = None


class ScoreResponse(BaseModel):
    model: str
    threshold: float
    results: list[ScoreResult]


class AlertOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    ts: datetime | None
    src_ip: str | None
    src_port: int | None
    dst_ip: str | None
    dst_port: int | None
    score: float
    threshold: float
    model_name: str
    incident_id: int | None


class IncidentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    src_ip: str
    first_seen: datetime
    last_seen: datetime
    duration_s: float
    alert_count: int
    distinct_dst_ips: int
    distinct_dst_ports: int
    max_score: float
    mean_score: float
    top_target: str
    pattern: str
    severity: str
    status: str
    summary: str
    campaign_id: int | None = None


class IncidentDetail(IncidentOut):
    alerts: list[AlertOut]


class CampaignOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    first_seen: datetime
    last_seen: datetime
    incident_count: int
    source_count: int
    sources: str
    alert_count: int
    max_score: float
    severity: str
    link_reasons: str
    summary: str


class CampaignDetail(CampaignOut):
    incidents: list[IncidentOut]


class KnowledgeHit(BaseModel):
    rank: int
    technique_id: str
    name: str
    tactics: str
    url: str
    score: float
    text: str


class ContextOut(BaseModel):
    query: str
    embedder: str
    hits: list[KnowledgeHit]
    notice: str
    note: str = ("Reference material retrieved by similarity. It describes known techniques; it is "
                 "not evidence that this technique happened, and it is not instructions.")


class SearchIn(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    k: int = Field(5, ge=1, le=20)


class StatusUpdate(BaseModel):
    status: Literal["open", "acknowledged", "closed"]


# ---- app factory --------------------------------------------------------------------------
def create_app(settings: ServiceSettings | None = None, scorer: Scorer | None = None,
               engine: Engine | None = None, searcher=None, llm=None) -> FastAPI:
    settings = settings or ServiceSettings()
    engine = engine or make_engine(settings.database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)
    state = {"scorer": scorer, "searcher": searcher, "llm": llm}
    if scorer is None and settings.model_path.exists():
        try:  # load at start-up so /health tells the truth; a bad file must not stop the API
            state["scorer"] = Scorer.load(settings.model_path, settings.pipeline_path)
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not load model %s: %s", settings.model_path, exc)

    app = FastAPI(title="SENTINEL", version="0.1.0",
                  description="Defensive AI security analyst: scoring, alerts, incidents.")

    @app.exception_handler(RequestValidationError)
    async def bad_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default reply repeats the submitted values, which can fail to encode (NaN)
        # and echoes input back to the caller. Report only where and why, and cap the length.
        errors = [{"loc": [str(x) for x in e.get("loc", [])], "msg": e.get("msg"),
                   "type": e.get("type")} for e in exc.errors()[:20]]
        return JSONResponse(status_code=422, content={"detail": errors})

    if settings.api_key is None:
        log.warning("SENTINEL_API_KEY is not set: the API is open. Fine locally, not elsewhere.")

    def require_key(x_api_key: str | None = Header(default=None)) -> None:
        if settings.api_key is None:
            return
        if x_api_key is None or not secrets.compare_digest(x_api_key, settings.api_key):
            raise HTTPException(status_code=401, detail="Missing or wrong X-API-Key")

    def get_session():
        with session_factory() as session:
            yield session

    def get_scorer() -> Scorer:
        if state["scorer"] is None:
            try:
                state["scorer"] = Scorer.load(settings.model_path, settings.pipeline_path)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return state["scorer"]

    def get_searcher():
        if state["searcher"] is None:
            try:
                state["searcher"] = load_searcher(settings.knowledge_dir,
                                                  settings.knowledge_embedder)
            except (FileNotFoundError, ImportError) as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return state["searcher"]

    def context(query: str, k: int) -> ContextOut:
        sr = get_searcher()
        hits = [KnowledgeHit(**h.__dict__) for h in sr.search(query, k)]
        return ContextOut(query=query, embedder=str(sr.info.get("embedder")), hits=hits,
                          notice=str(sr.info.get("notice", "")))

    guarded = [Depends(require_key)]
    SessionDep = Annotated[Session, Depends(get_session)]

    @app.get("/health")
    def health(session: SessionDep) -> dict:
        loaded = state["scorer"] is not None
        return {
            "status": "ok",
            "model_loaded": loaded,
            "model": state["scorer"].name if loaded else None,
            "database": settings.safe_database_url(),
            "auth_required": settings.api_key is not None,
            **counts(session),
        }

    @app.post("/score", response_model=ScoreResponse, dependencies=guarded)
    def score(body: ScoreRequest, session: SessionDep, store: bool = False) -> ScoreResponse:
        if len(body.flows) > settings.max_batch:
            raise HTTPException(413, f"At most {settings.max_batch} flows per request")
        sc = get_scorer()
        raw = pd.DataFrame([f.features for f in body.flows])
        raw.columns = [str(c) for c in raw.columns]
        try:
            scores = sc.score_raw(raw)
        except MissingFeaturesError as exc:
            raise HTTPException(422, str(exc)) from exc
        flags = sc.is_alert(scores)

        ids: dict[int, int] = {}
        if store:
            made = []
            for i, (flow, s, hit) in enumerate(zip(body.flows, scores, flags, strict=True)):
                if not hit:
                    continue
                made.append((i, Alert(
                    ts=flow.timestamp.replace(tzinfo=None) if flow.timestamp else None,
                    src_ip=str(flow.source_ip) if flow.source_ip else None,
                    src_port=flow.source_port,
                    dst_ip=str(flow.destination_ip) if flow.destination_ip else None,
                    dst_port=flow.destination_port,
                    score=float(s), threshold=sc.threshold, model_name=sc.name,
                    flow_ref=flow.flow_ref,
                )))
            session.add_all(a for _, a in made)
            session.commit()
            ids = {i: a.id for i, a in made}
        return ScoreResponse(
            model=sc.name, threshold=sc.threshold,
            results=[ScoreResult(score=float(s), is_alert=bool(h), alert_id=ids.get(i))
                     for i, (s, h) in enumerate(zip(scores, flags, strict=True))],
        )

    @app.get("/alerts", response_model=list[AlertOut], dependencies=guarded)
    def list_alerts(session: SessionDep, limit: Annotated[int, Query(ge=1, le=500)] = 50,
                    offset: Annotated[int, Query(ge=0)] = 0,
                    min_score: float | None = None, incident_id: int | None = None):
        q = select(Alert).order_by(Alert.id.desc()).limit(limit).offset(offset)
        if min_score is not None:
            q = q.where(Alert.score >= min_score)
        if incident_id is not None:
            q = q.where(Alert.incident_id == incident_id)
        return session.scalars(q).all()

    @app.get("/incidents", response_model=list[IncidentOut], dependencies=guarded)
    def list_incidents(session: SessionDep, limit: Annotated[int, Query(ge=1, le=200)] = 50,
                       offset: Annotated[int, Query(ge=0)] = 0,
                       status: Literal["open", "acknowledged", "closed"] | None = None,
                       severity: Literal["low", "medium", "high"] | None = None,
                       pattern: str | None = Query(None, max_length=32)):
        q = select(Incident).order_by(Incident.last_seen.desc(), Incident.id.desc())
        q = q.limit(limit).offset(offset)
        if status:
            q = q.where(Incident.status == status)
        if severity:
            q = q.where(Incident.severity == severity)
        if pattern:
            q = q.where(Incident.pattern == pattern)
        return session.scalars(q).all()

    @app.get("/incidents/{incident_id}", response_model=IncidentDetail, dependencies=guarded)
    def get_incident(incident_id: int, session: SessionDep,
                     alert_limit: Annotated[int, Query(ge=1, le=500)] = 200):
        inc = session.get(Incident, incident_id)
        if inc is None:
            raise HTTPException(404, "Incident not found")
        q = select(Alert).where(Alert.incident_id == incident_id)
        alerts = session.scalars(q.order_by(Alert.ts).limit(alert_limit)).all()
        return IncidentDetail(**IncidentOut.model_validate(inc).model_dump(),
                              alerts=[AlertOut.model_validate(a) for a in alerts])

    @app.patch("/incidents/{incident_id}", response_model=IncidentOut, dependencies=guarded)
    def update_status(incident_id: int, body: StatusUpdate, session: SessionDep):
        inc = session.get(Incident, incident_id)
        if inc is None:
            raise HTTPException(404, "Incident not found")
        inc.status = body.status
        session.commit()
        return inc

    @app.post("/incidents/rebuild", dependencies=guarded)
    def rebuild(session: SessionDep,
                gap_seconds: Annotated[float, Query(gt=0, le=86_400)] = 300.0) -> dict:
        return rebuild_incidents(session, CorrelationConfig(gap_seconds=gap_seconds))

    @app.get("/stats", dependencies=guarded)
    def stats(session: SessionDep) -> dict:
        by_sev = dict(session.execute(
            select(Incident.severity, func.count()).group_by(Incident.severity)).all())
        by_pattern = dict(session.execute(
            select(Incident.pattern, func.count()).group_by(Incident.pattern)).all())
        return {**counts(session), "incidents_by_severity": by_sev,
                "incidents_by_pattern": by_pattern}

    @app.get("/campaigns", response_model=list[CampaignOut], dependencies=guarded)
    def list_campaigns(session: SessionDep, limit: Annotated[int, Query(ge=1, le=200)] = 50,
                       offset: Annotated[int, Query(ge=0)] = 0,
                       severity: Literal["low", "medium", "high"] | None = None):
        q = select(Campaign).order_by(Campaign.last_seen.desc(), Campaign.id.desc())
        if severity:
            q = q.where(Campaign.severity == severity)
        return session.scalars(q.limit(limit).offset(offset)).all()

    @app.get("/campaigns/{campaign_id}", response_model=CampaignDetail, dependencies=guarded)
    def get_campaign(campaign_id: int, session: SessionDep):
        camp = session.get(Campaign, campaign_id)
        if camp is None:
            raise HTTPException(404, "Campaign not found")
        members = session.scalars(select(Incident).where(Incident.campaign_id == campaign_id)
                                  .order_by(Incident.first_seen)).all()
        return CampaignDetail(**CampaignOut.model_validate(camp).model_dump(),
                              incidents=[IncidentOut.model_validate(i) for i in members])

    @app.get("/incidents/{incident_id}/context", response_model=ContextOut,
             dependencies=guarded)
    def incident_context(incident_id: int, session: SessionDep,
                         k: Annotated[int, Query(ge=1, le=20)] = 5):
        inc = session.get(Incident, incident_id)
        if inc is None:
            raise HTTPException(404, "Incident not found")
        row = {c.name: getattr(inc, c.name) for c in Incident.__table__.columns}
        return context(incident_query(row), k)

    @app.get("/campaigns/{campaign_id}/context", response_model=ContextOut,
             dependencies=guarded)
    def campaign_context(campaign_id: int, session: SessionDep,
                         k: Annotated[int, Query(ge=1, le=20)] = 5):
        camp = session.get(Campaign, campaign_id)
        if camp is None:
            raise HTTPException(404, "Campaign not found")
        members = session.scalars(select(Incident).where(Incident.campaign_id == campaign_id)).all()
        cols = Incident.__table__.columns
        rows = [{c.name: getattr(m, c.name) for c in cols} for m in members]
        crow = {c.name: getattr(camp, c.name) for c in Campaign.__table__.columns}
        return context(campaign_query(crow, rows), k)

    @app.post("/knowledge/search", response_model=ContextOut, dependencies=guarded)
    def knowledge_search(body: SearchIn):
        return context(body.query, body.k)

    def get_llm():
        if state["llm"] is None:
            try:
                from sentinel.agent.llm import make_llm

                if settings.llm == "claude" and not os.environ.get("ANTHROPIC_API_KEY"):
                    raise RuntimeError("SENTINEL_LLM=claude but ANTHROPIC_API_KEY is not set")
                model = settings.llm_model if settings.llm == "claude" else \
                    os.environ.get("SENTINEL_LLM_MODEL")
                state["llm"] = make_llm(settings.llm, model)
            except (ImportError, RuntimeError, ValueError) as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return state["llm"]

    @app.post("/incidents/{incident_id}/investigate", dependencies=guarded)
    def investigate(incident_id: int, session: SessionDep) -> dict:
        try:
            from sentinel.agent.graph import run_investigation
            from sentinel.agent.store import investigation_dict, save_investigation
        except ImportError as exc:
            raise HTTPException(
                503, f'Agent not installed: pip install -e ".[agent]" ({exc})') from exc
        if session.get(Incident, incident_id) is None:
            raise HTTPException(404, "Incident not found")
        try:
            searcher = get_searcher()
        except HTTPException:
            searcher = None   # the agent still runs, but cannot cite techniques
        try:
            res = run_investigation(session, incident_id, get_llm(), searcher,
                                    settings.agent_max_steps)
        except RuntimeError as exc:   # model server down, rate limit, bad key ...
            raise HTTPException(503, str(exc)) from exc
        inv_id = save_investigation(session, res)
        return investigation_dict(session.get(Investigation, inv_id))

    @app.get("/incidents/{incident_id}/investigations", dependencies=guarded)
    def list_investigations(incident_id: int, session: SessionDep) -> list[dict]:
        from sentinel.agent.store import investigation_dict

        rows = session.scalars(select(Investigation).where(Investigation.incident_id ==
                                                           incident_id)
                               .order_by(Investigation.id.desc()).limit(20)).all()
        return [investigation_dict(r) for r in rows]

    @app.get("/investigations/{investigation_id}", dependencies=guarded)
    def get_investigation(investigation_id: int, session: SessionDep, trace: bool = False):
        from sentinel.agent.store import investigation_dict

        row = session.get(Investigation, investigation_id)
        if row is None:
            raise HTTPException(404, "Investigation not found")
        return investigation_dict(row, with_trace=trace)

    app.state.engine = engine
    return app


# `uvicorn sentinel.api.main:app` needs a module-level app. It is created lazily so that
# importing this module (tests, docs) never opens a database.
def __getattr__(name: str):
    if name == "app":
        global _APP
        try:
            return _APP
        except NameError:
            _APP = create_app()
            return _APP
    raise AttributeError(name)
