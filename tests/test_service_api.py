"""API and database tests with a tiny SYNTHETIC model. Nothing here is a reported result."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

from sentinel.api.main import create_app
from sentinel.config import FeatureConfig
from sentinel.features.pipeline import build_feature_pipeline
from sentinel.models.artifacts import ModelBundle
from sentinel.service.db import (
    Alert,
    Incident,
    counts,
    init_db,
    insert_alerts,
    make_engine,
    make_session_factory,
    rebuild_incidents,
)
from sentinel.service.scoring import Scorer
from sentinel.service.settings import ServiceSettings

COLS = ["destination_port", "flow_duration", "total_fwd_packets", "total_backward_packets",
        "total_length_of_fwd_packets", "total_length_of_bwd_packets"]


def _flows(n, attack, rng):
    scale = 20 if attack else 1
    pk = rng.integers(1, 5, n) * scale
    bk = rng.integers(0, 3, n) * scale
    return pd.DataFrame({
        "destination_port": rng.choice([80, 443, 22], n),
        "flow_duration": rng.integers(1000, 100000, n),
        "total_fwd_packets": pk, "total_backward_packets": bk,
        "total_length_of_fwd_packets": pk * 100, "total_length_of_bwd_packets": bk * 100,
    }).astype(float)


@pytest.fixture(scope="module")
def scorer():
    rng = np.random.default_rng(0)
    X = pd.concat([_flows(400, False, rng), _flows(100, True, rng)], ignore_index=True)
    y = np.r_[np.zeros(400, int), np.ones(100, int)]
    pipe = build_feature_pipeline(FeatureConfig()).fit(X)
    Xt = pipe.transform(X)
    model = RandomForestClassifier(n_estimators=30, random_state=0).fit(Xt, y)
    return Scorer(ModelBundle("test_rf", model, list(Xt.columns), 0.5), pipe)


def _settings(**kw):
    base = {"database_url": "sqlite://", "model_path": Path("nope.joblib"),
            "pipeline_path": Path("nope.joblib"), "api_key": None, "max_batch": 50}
    return ServiceSettings(**{**base, **kw})


@pytest.fixture
def client(scorer):
    app = create_app(_settings(), scorer=scorer, engine=make_engine("sqlite://"))
    return TestClient(app)


def _payload(n_attack=4, n_benign=2, src="10.0.0.9", seed=1, start="2017-07-07T10:00:00"):
    rng = np.random.default_rng(seed)
    flows = []
    for i, att in enumerate([True] * n_attack + [False] * n_benign):
        f = _flows(1, att, rng).iloc[0].to_dict()
        flows.append({"features": f, "source_ip": src, "destination_ip": "192.168.10.50",
                      "destination_port": int(f["destination_port"]),
                      "timestamp": (pd.Timestamp(start) + pd.Timedelta(seconds=10 * i)).isoformat(),
                      "flow_ref": f"t{i}"})
    return {"flows": flows}


def test_health_and_empty_lists(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["model_loaded"] and h["alerts"] == 0
    assert client.get("/alerts").json() == [] and client.get("/incidents").json() == []


def test_score_flags_attacks_and_does_not_store_by_default(client):
    r = client.post("/score", json=_payload()).json()
    flags = [x["is_alert"] for x in r["results"]]
    assert flags[:4] == [True] * 4 and flags[4:] == [False] * 2
    assert all(x["alert_id"] is None for x in r["results"])
    assert client.get("/health").json()["alerts"] == 0


def test_store_then_rebuild_gives_one_incident_with_alerts(client):
    r = client.post("/score?store=true", json=_payload(n_attack=5)).json()
    ids = [x["alert_id"] for x in r["results"] if x["is_alert"]]
    assert len(ids) == 5 and None not in ids
    rb = client.post("/incidents/rebuild").json()
    assert rb["incidents"] == 1 and rb["alerts"] == 5
    inc = client.get("/incidents").json()[0]
    assert inc["alert_count"] == 5 and inc["src_ip"] == "10.0.0.9"
    detail = client.get(f"/incidents/{inc['id']}").json()
    assert len(detail["alerts"]) == 5
    assert len(client.get(f"/alerts?incident_id={inc['id']}").json()) == 5
    assert client.get("/stats").json()["incidents"] == 1


def test_status_update_survives_rebuild(client):
    client.post("/score?store=true", json=_payload(n_attack=5))
    client.post("/incidents/rebuild")
    inc = client.get("/incidents").json()[0]
    url = f"/incidents/{inc['id']}"
    assert client.patch(url, json={"status": "acknowledged"}).status_code == 200
    client.post("/incidents/rebuild")
    assert client.get("/incidents").json()[0]["status"] == "acknowledged"
    assert client.patch(url, json={"status": "deleted"}).status_code == 422
    assert client.get("/incidents?status=acknowledged").json()
    assert client.get("/incidents/99999").status_code == 404


def test_bad_input_is_rejected(client):
    p = _payload(n_attack=1, n_benign=0)
    missing = {"flows": [{"features": {"flow_duration": 5.0}}]}
    assert client.post("/score", json=missing).status_code == 422
    p["flows"][0]["features"]["flow_duration"] = float("nan")
    assert client.post("/score", data='{"flows":[{"features":{"a":NaN}}]}',
                       headers={"content-type": "application/json"}).status_code == 422
    p = _payload(n_attack=1, n_benign=0)
    p["flows"][0]["source_ip"] = "not-an-ip"
    assert client.post("/score", json=p).status_code == 422
    assert client.post("/score", json={"flows": []}).status_code == 422
    assert client.post("/score", json=_payload(n_attack=30, n_benign=30)).status_code == 413


def test_raw_cic_header_names_are_accepted(client):
    p = _payload(n_attack=1, n_benign=0)
    f = p["flows"][0]["features"]
    p["flows"][0]["features"] = {" Flow Duration": f["flow_duration"],
                                 " Destination Port": f["destination_port"],
                                 " Total Fwd Packets": f["total_fwd_packets"],
                                 " Total Backward Packets": f["total_backward_packets"],
                                 "Total Length of Fwd Packets": f["total_length_of_fwd_packets"],
                                 " Total Length of Bwd Packets": f["total_length_of_bwd_packets"]}
    assert client.post("/score", json=p).status_code == 200


def test_api_key_is_enforced_but_health_stays_open(scorer):
    app = create_app(_settings(api_key="s3cret"), scorer=scorer, engine=make_engine("sqlite://"))
    c = TestClient(app)
    assert c.get("/health").status_code == 200
    assert c.get("/alerts").status_code == 401
    assert c.get("/alerts", headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.get("/alerts", headers={"X-API-Key": "s3cret"}).status_code == 200
    assert "s3cret" not in c.get("/health").text


def test_missing_model_gives_clear_503():
    app = create_app(_settings(), scorer=None, engine=make_engine("sqlite://"))
    r = TestClient(app).post("/score", json=_payload())
    assert r.status_code == 503 and "not found" in r.json()["detail"]


def test_database_layer_roundtrip_with_missing_values():
    engine = make_engine("sqlite://")
    init_db(engine)
    factory = make_session_factory(engine)
    ts = pd.Timestamp("2017-07-07 10:00:00")
    df = pd.DataFrame({
        "ts": [ts, ts + pd.Timedelta(seconds=30), pd.NaT],
        "src_ip": ["1.1.1.1", "1.1.1.1", None], "src_port": [5, 6, np.nan],
        "dst_ip": ["9.9.9.9"] * 3, "dst_port": [80.0, 80.0, np.nan],
        "score": [0.9, 0.8, 0.7], "threshold": 0.5, "model_name": "m",
        "is_attack": [True, True, False], "true_label": ["A", "A", "BENIGN"],
    })
    with factory() as s:
        assert insert_alerts(s, df) == 3
        out = rebuild_incidents(s)
        assert out == {"alerts": 3, "incidents": 1, "campaigns": 0,
                       "alerts_without_source_or_time": 1}
        assert counts(s) == {"alerts": 3, "incidents": 1, "campaigns": 0}
        orphan = s.query(Alert).filter(Alert.incident_id.is_(None)).count()
        assert orphan == 1 and s.query(Incident).one().alert_count == 2
        # running it twice gives the same answer (idempotent)
        assert rebuild_incidents(s)["incidents"] == 1
        assert s.query(Incident).count() == 1


def test_campaign_endpoints(client):
    def wave(src, dst):
        p = _payload(n_attack=4, n_benign=0, src=src)
        for f in p["flows"]:
            f["destination_ip"] = dst
            f["destination_port"] = 8080
        return p

    for host in ("10.0.0.5", "10.0.0.6", "10.0.0.7"):
        client.post("/score?store=true", json=wave(host, "203.0.113.9"))
    rb = client.post("/incidents/rebuild").json()
    assert rb["incidents"] == 3 and rb["campaigns"] == 1
    camps = client.get("/campaigns").json()
    assert len(camps) == 1 and camps[0]["source_count"] == 3
    detail = client.get(f"/campaigns/{camps[0]['id']}").json()
    assert len(detail["incidents"]) == 3
    assert {i["campaign_id"] for i in detail["incidents"]} == {camps[0]["id"]}
    assert client.get("/campaigns/999").status_code == 404
    assert client.get("/health").json()["campaigns"] == 1


def test_knowledge_endpoints(scorer, tmp_path):
    import json as _json

    from sentinel.rag.attack import chunk_techniques, parse_bundle
    from sentinel.rag.index import build_index

    objs = [{"type": "marking-definition", "id": "m", "definition": {"statement": "N."}}] + [
        {"type": "attack-pattern", "id": f"a{i}", "name": n, "description": d,
         "kill_chain_phases": [{"kill_chain_name": "mitre-attack", "phase_name": "x"}],
         "external_references": [{"source_name": "mitre-attack", "external_id": f"T900{i}"}]}
        for i, (n, d) in enumerate([("Port Probing", "scan many ports to find open services"),
                                    ("Remote Control", "hosts contact a controller server"),
                                    ("Login Guessing", "many passwords tried on a login service")])]
    path = tmp_path / "b.json"
    path.write_text(_json.dumps({"objects": objs}))
    techs, info = parse_bundle(path)
    searcher = build_index(chunk_techniques(techs), "tfidf", info)
    app = create_app(_settings(), scorer=scorer, engine=make_engine("sqlite://"), searcher=searcher)
    c = TestClient(app)
    r = c.post("/knowledge/search", json={"query": "guessing passwords on login", "k": 2}).json()
    assert r["hits"][0]["technique_id"] == "T9002" and r["notice"] == "N."
    assert "not evidence" in r["note"]
    assert c.post("/knowledge/search", json={"query": "x"}).status_code == 422
    p = _payload(n_attack=5, n_benign=0)
    c.post("/score?store=true", json=p)
    c.post("/incidents/rebuild")
    inc = c.get("/incidents").json()[0]
    ctx = c.get(f"/incidents/{inc['id']}/context?k=2").json()
    assert ctx["query"] and len(ctx["hits"]) == 2
    assert c.get("/incidents/999/context").status_code == 404
    assert c.get("/campaigns/999/context").status_code == 404


def test_knowledge_endpoint_without_index_gives_503(scorer, tmp_path):
    s = _settings(knowledge_dir=tmp_path / "nothing")
    c = TestClient(create_app(s, scorer=scorer, engine=make_engine("sqlite://")))
    r = c.post("/knowledge/search", json={"query": "port scan"})
    assert r.status_code == 503 and "sentinel.rag build" in r.json()["detail"]
