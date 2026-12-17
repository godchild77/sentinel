"""Campaign linking tests on SYNTHETIC alerts, shaped like the Bot case seen in EXP-012b."""
import pandas as pd
from sqlalchemy import MetaData, Table, create_engine, inspect, text

from sentinel.service.correlation import (
    CorrelationConfig,
    assign_incidents,
    evaluate_campaigns,
    link_campaigns,
    summarize_campaigns,
    summarize_incidents,
)
from sentinel.service.db import Base, init_db

T0 = pd.Timestamp("2017-07-07 10:50:00")
C2 = "205.174.165.73"          # the outside address in the real Bot case
BOTS = ["192.168.10.5", "192.168.10.8", "192.168.10.9", "192.168.10.14", "192.168.10.15"]


def _frame(rows):
    df = pd.DataFrame(rows, columns=["src_ip", "sec", "dst_ip", "dst_port", "score"])
    df["ts"] = T0 + pd.to_timedelta(df["sec"], unit="s")
    df["id"] = range(len(df))
    return df


def _run(rows, cfg=None):
    cfg = cfg or CorrelationConfig()
    keyed = assign_incidents(_frame(rows), cfg)
    inc = summarize_incidents(keyed, cfg)
    linked, links = link_campaigns(keyed, inc, cfg)
    return keyed, linked, links, summarize_campaigns(linked, links)


def _bot_rows(offset=0):
    rows = [(b, offset + 60 * i + j, C2, 8080, .99) for j, b in enumerate(BOTS) for i in range(6)]
    rows += [(C2, offset + 30 + 60 * i, BOTS[i % 5], 4000 + i, .9) for i in range(10)]
    return rows


def test_bot_activity_becomes_one_campaign():
    _, linked, _, camps = _run(_bot_rows())
    assert len(linked) == 6                         # still six incidents (unchanged)
    assert len(camps) == 1                          # ... but one campaign
    c = camps.iloc[0]
    assert c["incident_count"] == 6 and c["source_count"] == 6
    assert set(c["link_reasons"].split(", ")) == {"shared-target", "reverse-direction"}


def test_same_target_far_apart_in_time_is_not_linked():
    rows = [("10.0.0.1", i, "9.9.9.9", 80, .9) for i in range(5)]
    rows += [("10.0.0.2", 7200 + i, "9.9.9.9", 80, .9) for i in range(5)]  # two hours later
    _, linked, _, camps = _run(rows)
    assert camps.empty and (linked["campaign_key"] == -1).all()


def test_different_targets_at_same_time_are_not_linked():
    rows = [("10.0.0.1", i, "9.9.9.9", 80, .9) for i in range(5)]
    rows += [("10.0.0.2", i, "8.8.8.8", 443, .9) for i in range(5)]
    assert _run(rows)[3].empty


def test_rules_can_be_switched_off():
    cfg = CorrelationConfig(link_shared_target=False, link_reverse_direction=False)
    assert _run(_bot_rows(), cfg)[3].empty
    only_reverse = CorrelationConfig(link_shared_target=False)
    camps = _run(_bot_rows(), only_reverse)[3]
    assert len(camps) == 1 and camps.iloc[0]["link_reasons"] == "reverse-direction"


def test_two_separate_bot_waves_are_two_campaigns():
    camps = _run(_bot_rows(0) + _bot_rows(10_000))[3]
    assert len(camps) == 2


def test_campaigns_never_read_labels():
    a = _frame(_bot_rows())
    b = a.assign(is_attack=False, true_label="BENIGN")
    ka, kb = assign_incidents(a), assign_incidents(b)
    ca = link_campaigns(ka, summarize_incidents(ka))[0]["campaign_key"].tolist()
    cb = link_campaigns(kb, summarize_incidents(kb))[0]["campaign_key"].tolist()
    assert ca == cb


def test_evaluation_reports_purity_per_campaign():
    df = _frame(_bot_rows())
    df["is_attack"] = True
    df["true_label"] = "Bot"
    keyed = assign_incidents(df)
    linked, links = link_campaigns(keyed, summarize_incidents(keyed))
    ev = evaluate_campaigns(keyed, linked, summarize_campaigns(linked, links))
    assert ev["campaigns"] == 1 and ev["campaigns_at_least_90pct_real_attack"] == 1
    assert ev["detail"][0]["top_true_labels"] == {"Bot": 40}


def test_old_database_gets_campaign_column_added(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    old = MetaData()   # rebuild the Phase 4 schema: no campaigns table, no campaign_id column
    for table in Base.metadata.sorted_tables:
        if table.name != "campaigns":
            Table(table.name, old, *[c._copy() for c in table.columns if c.name != "campaign_id"])
    old.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text(
            "INSERT INTO incidents (id, src_ip, first_seen, last_seen, duration_s, alert_count, "
            "distinct_dst_ips, distinct_dst_ports, max_score, mean_score, top_target, "
            "top_target_share, pattern, severity, status, summary, created_at) VALUES "
            "(1, '1.1.1.1', '2017-07-07', '2017-07-07', 0, 1, 1, 1, .9, .9, 'x', 1, 'isolated', "
            "'low', 'open', 's', '2017-07-07')"))
    assert "campaign_id" not in {c["name"] for c in inspect(engine).get_columns("incidents")}
    init_db(engine)
    cols = {c["name"] for c in inspect(engine).get_columns("incidents")}
    assert "campaign_id" in cols and inspect(engine).has_table("campaigns")
    with engine.connect() as conn:   # existing rows survive
        assert conn.execute(text("SELECT src_ip FROM incidents")).scalar() == "1.1.1.1"
