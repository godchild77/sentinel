"""Database layer (SQLAlchemy 2.0). Works on SQLite (default, zero setup) and PostgreSQL.

Three tables:
  alerts      one row per flow the detector flagged
  incidents   one row per group of related alerts from one source (see correlation.py)
  campaigns   one row per group of related incidents (Phase 4b, see correlation.py)
  investigations  one row per agent run on an incident (Phase 6): report, checks, token usage

`true_label` / `is_attack` are EVALUATION-ONLY columns, filled only when replaying benchmark
data. Live alerts leave them empty, and nothing in correlation reads them.

Only portable column types are used (no PostgreSQL-specific features), so the same code runs on
both databases. Tested on SQLite; the PostgreSQL URL is a configuration switch.
"""
from __future__ import annotations

import logging
from datetime import UTC, datetime

import pandas as pd
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    delete,
    func,
    insert,
    inspect,
    select,
    text,
    update,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool

from sentinel.service.correlation import (
    CorrelationConfig,
    assign_incidents,
    link_campaigns,
    summarize_campaigns,
    summarize_incidents,
)

log = logging.getLogger(__name__)

INCIDENT_STATUSES = ("open", "acknowledged", "closed")


def _now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class Campaign(Base):
    __tablename__ = "campaigns"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    first_seen: Mapped[datetime] = mapped_column(DateTime, index=True)
    last_seen: Mapped[datetime] = mapped_column(DateTime)
    incident_count: Mapped[int] = mapped_column(Integer)
    source_count: Mapped[int] = mapped_column(Integer)
    sources: Mapped[str] = mapped_column(Text)
    alert_count: Mapped[int] = mapped_column(Integer)
    max_score: Mapped[float] = mapped_column(Float)
    severity: Mapped[str] = mapped_column(String(16), index=True)
    link_reasons: Mapped[str] = mapped_column(String(128))
    summary: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class Incident(Base):
    __tablename__ = "incidents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    src_ip: Mapped[str] = mapped_column(String(64), index=True)
    first_seen: Mapped[datetime] = mapped_column(DateTime, index=True)
    last_seen: Mapped[datetime] = mapped_column(DateTime)
    duration_s: Mapped[float] = mapped_column(Float)
    alert_count: Mapped[int] = mapped_column(Integer)
    distinct_dst_ips: Mapped[int] = mapped_column(Integer)
    distinct_dst_ports: Mapped[int] = mapped_column(Integer)
    max_score: Mapped[float] = mapped_column(Float)
    mean_score: Mapped[float] = mapped_column(Float)
    top_target: Mapped[str] = mapped_column(String(128))
    top_target_share: Mapped[float] = mapped_column(Float)
    pattern: Mapped[str] = mapped_column(String(32), index=True)
    severity: Mapped[str] = mapped_column(String(16), index=True)
    status: Mapped[str] = mapped_column(String(16), default="open", index=True)
    summary: Mapped[str] = mapped_column(Text)
    campaign_id: Mapped[int | None] = mapped_column(
        ForeignKey("campaigns.id", ondelete="SET NULL"), index=True, nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class Alert(Base):
    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[datetime | None] = mapped_column(DateTime, index=True, nullable=True)
    src_ip: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    src_port: Mapped[int | None] = mapped_column(Integer, nullable=True)
    dst_ip: Mapped[str | None] = mapped_column(String(64), nullable=True)
    dst_port: Mapped[int | None] = mapped_column(Integer, nullable=True)
    score: Mapped[float] = mapped_column(Float, index=True)
    threshold: Mapped[float] = mapped_column(Float)
    model_name: Mapped[str] = mapped_column(String(64))
    flow_ref: Mapped[str | None] = mapped_column(String(128), nullable=True)
    true_label: Mapped[str | None] = mapped_column(String(64), nullable=True)   # evaluation only
    is_attack: Mapped[bool | None] = mapped_column(Boolean, nullable=True)     # evaluation only
    incident_id: Mapped[int | None] = mapped_column(
        ForeignKey("incidents.id", ondelete="SET NULL"), index=True, nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class Investigation(Base):
    __tablename__ = "investigations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    incident_id: Mapped[int | None] = mapped_column(
        ForeignKey("incidents.id", ondelete="SET NULL"), index=True, nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    llm: Mapped[str] = mapped_column(String(32))
    model: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(String(32), index=True)
    verdict: Mapped[str | None] = mapped_column(String(32), nullable=True)
    confidence: Mapped[str | None] = mapped_column(String(16), nullable=True)
    steps: Mapped[int] = mapped_column(Integer, default=0)
    tool_calls: Mapped[int] = mapped_column(Integer, default=0)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    report_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    problems_json: Mapped[str] = mapped_column(Text, default="[]")
    trace_json: Mapped[str] = mapped_column(Text, default="[]")


ALERT_FIELDS = ("ts", "src_ip", "src_port", "dst_ip", "dst_port", "score", "threshold",
                "model_name", "flow_ref", "true_label", "is_attack")


def make_engine(url: str) -> Engine:
    """SQLite needs two tweaks for a web app; PostgreSQL needs none."""
    if url.startswith("sqlite"):
        kwargs: dict = {"connect_args": {"check_same_thread": False}}
        if url in ("sqlite://", "sqlite:///:memory:"):
            kwargs["poolclass"] = StaticPool   # one shared in-memory database (tests)
        else:
            from sqlalchemy.engine import make_url

            path = make_url(url).database
            if path:
                import pathlib

                pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        return create_engine(url, **kwargs)
    return create_engine(url, pool_pre_ping=True)


def init_db(engine: Engine) -> None:
    Base.metadata.create_all(engine)   # creates missing TABLES, never changes existing ones
    _add_missing_columns(engine)


def _add_missing_columns(engine: Engine) -> None:
    """Tiny upgrade step: add NEW nullable columns to tables made by an older version.

    Example: Phase 4 databases have an incidents table without campaign_id. create_all() does not
    alter existing tables, so we add the column here. Only additive, only nullable columns; anything
    bigger needs a real migration tool (Alembic), which is not set up yet. Table and column names
    come from our own code, never from user input, so building the SQL text is safe.
    """
    insp = inspect(engine)
    for table in Base.metadata.sorted_tables:
        if not insp.has_table(table.name):
            continue
        have = {c["name"] for c in insp.get_columns(table.name)}
        for col in table.columns:
            if col.name in have:
                continue
            if not col.nullable:
                raise RuntimeError(
                    f"Table {table.name} lacks required column {col.name}; recreate the database"
                )
            col_type = col.type.compile(engine.dialect)
            with engine.begin() as conn:
                conn.execute(text(f"ALTER TABLE {table.name} ADD COLUMN {col.name} {col_type}"))
            log.info("Database upgraded: added %s.%s", table.name, col.name)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


def _clean(value):
    """pandas NaN / NaT / numpy scalars -> plain Python values the database accepts."""
    if value is None or (not isinstance(value, str | bool) and pd.isna(value)):
        return None
    if hasattr(value, "to_pydatetime"):
        return value.to_pydatetime()
    if hasattr(value, "item"):
        return value.item()
    return value


def insert_alerts(session: Session, alerts: pd.DataFrame, chunk: int = 5000) -> int:
    """Bulk insert. Missing optional columns become NULL. Returns rows inserted."""
    n = 0
    cols = [c for c in ALERT_FIELDS if c in alerts.columns]
    for start in range(0, len(alerts), chunk):
        part = alerts.iloc[start:start + chunk]
        records = [{c: _clean(v) for c, v in zip(cols, row, strict=True)}
                   for row in part[cols].itertuples(index=False, name=None)]
        if records:
            session.execute(insert(Alert), records)
            n += len(records)
    session.commit()
    return n


def alerts_frame(session: Session) -> pd.DataFrame:
    stmt = select(Alert.id, Alert.ts, Alert.src_ip, Alert.dst_ip, Alert.dst_port, Alert.score,
                  Alert.is_attack, Alert.true_label)
    rows = session.execute(stmt).all()
    df = pd.DataFrame(rows, columns=["id", "ts", "src_ip", "dst_ip", "dst_port", "score",
                                     "is_attack", "true_label"])
    df["ts"] = pd.to_datetime(df["ts"])
    return df


def rebuild_incidents(session: Session, cfg: CorrelationConfig | None = None) -> dict:
    """Recompute ALL incidents from ALL stored alerts (a batch job, simple and correct).

    An analyst's work is kept: an incident that starts at the same time from the same source as
    before keeps its status (open / acknowledged / closed). Limits: incident ids change on every
    rebuild, and incremental updating is not implemented yet.
    """
    cfg = cfg or CorrelationConfig()
    alerts = alerts_frame(session)
    kept_status = {
        (r.src_ip, pd.Timestamp(r.first_seen)): r.status
        for r in session.execute(select(Incident.src_ip, Incident.first_seen, Incident.status))
        if r.status != "open"
    }
    session.execute(update(Alert).values(incident_id=None))
    session.execute(delete(Incident))
    session.execute(delete(Campaign))
    session.commit()
    if alerts.empty:
        return {"alerts": 0, "incidents": 0, "campaigns": 0, "alerts_without_source_or_time": 0}

    keyed = assign_incidents(alerts, cfg)
    summary = summarize_incidents(keyed, cfg)
    key_to_id: dict[int, int] = {}
    for rec in summary.to_dict("records"):
        key = rec.pop("incident_key")
        rec["first_seen"] = pd.Timestamp(rec["first_seen"]).to_pydatetime()
        rec["last_seen"] = pd.Timestamp(rec["last_seen"]).to_pydatetime()
        rec["status"] = kept_status.get((rec["src_ip"], pd.Timestamp(rec["first_seen"])), "open")
        inc = Incident(**rec)
        session.add(inc)
        session.flush()
        key_to_id[int(key)] = inc.id
    links = [{"id": int(a), "incident_id": key_to_id[int(k)]}
             for a, k in zip(keyed["id"], keyed["incident_key"], strict=True) if k >= 0]
    for start in range(0, len(links), 5000):
        session.execute(update(Alert), links[start:start + 5000])

    linked, edges = link_campaigns(keyed, summary, cfg)
    campaigns = summarize_campaigns(linked, edges)
    for rec in campaigns.to_dict("records"):
        members = rec.pop("incident_keys")
        rec.pop("campaign_key")
        rec["first_seen"] = pd.Timestamp(rec["first_seen"]).to_pydatetime()
        rec["last_seen"] = pd.Timestamp(rec["last_seen"]).to_pydatetime()
        camp = Campaign(**rec)
        session.add(camp)
        session.flush()
        session.execute(update(Incident), [{"id": key_to_id[k], "campaign_id": camp.id}
                                           for k in members])
    session.commit()
    return {
        "alerts": int(len(alerts)),
        "incidents": int(len(summary)),
        "campaigns": int(len(campaigns)),
        "alerts_without_source_or_time": int((keyed["incident_key"] < 0).sum()),
    }


def counts(session: Session) -> dict:
    return {
        "alerts": session.scalar(select(func.count()).select_from(Alert)) or 0,
        "incidents": session.scalar(select(func.count()).select_from(Incident)) or 0,
        "campaigns": session.scalar(select(func.count()).select_from(Campaign)) or 0,
    }
