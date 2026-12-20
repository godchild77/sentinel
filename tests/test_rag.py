"""RAG tests on a tiny SYNTHETIC ATT&CK-like bundle (text written for the test, not MITRE's)."""
import json

import numpy as np
import pytest

from sentinel.rag.attack import chunk_techniques, clean_text, fetch_attack, parse_bundle
from sentinel.rag.embedders import MiniLMEmbedder, TfidfEmbedder
from sentinel.rag.evaluate import evaluate_queries, first_relevant_rank, score_ranks
from sentinel.rag.index import Hit, HybridIndex, VectorIndex, build_index, load_searcher
from sentinel.rag.queries import campaign_query, incident_query


def _tech(sid, tid, name, tactic, desc, **extra):
    return {"type": "attack-pattern", "id": sid, "name": name, "description": desc,
            "kill_chain_phases": [{"kill_chain_name": "mitre-attack", "phase_name": tactic}],
            "external_references": [{"source_name": "mitre-attack", "external_id": tid,
                                     "url": f"https://example.test/{tid}"}], **extra}


@pytest.fixture
def bundle(tmp_path):
    objs = [
        {"type": "x-mitre-collection", "id": "c", "x_mitre_version": "99.0", "modified": "2026"},
        {"type": "marking-definition", "id": "m", "definition": {"statement": "Test notice."}},
        _tech("a1", "T9001", "Port Probing", "discovery",
              "Adversaries scan ports to find open services. (Citation: Some Report) "
              "See [the guide](https://x.test) and <code>nmap</code>."),
        _tech("a2", "T9002", "Password Spraying Test", "credential-access",
              "Adversaries try many passwords against login services such as SSH and FTP.\n\n"
              + "Long sentence about passwords and logins. " * 40),
        _tech("a3", "T9003", "Service Flood", "impact",
              "Adversaries send a flood of requests to exhaust a web server and deny service."),
        _tech("a4", "T9004", "Old Revoked", "impact", "revoked text", revoked=True),
        _tech("a5", "T9005", "Old Deprecated", "impact", "deprecated text",
              x_mitre_deprecated=True),
        {"type": "course-of-action", "id": "coa1", "name": "Account Lockout Policy"},
        {"type": "relationship", "id": "r1", "relationship_type": "mitigates",
         "source_ref": "coa1", "target_ref": "a2"},
        {"type": "x-mitre-analytic", "id": "an1", "description": "Detect many ports probed fast."},
        {"type": "x-mitre-detection-strategy", "id": "ds1", "name": "d",
         "x_mitre_analytic_refs": ["an1"]},
        {"type": "relationship", "id": "r2", "relationship_type": "detects",
         "source_ref": "ds1", "target_ref": "a1"},
    ]
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps({"type": "bundle", "objects": objs}))
    return path


def test_parse_keeps_live_techniques_with_mitigations_and_detections(bundle):
    techs, info = parse_bundle(bundle)
    assert [t.technique_id for t in techs] == ["T9001", "T9002", "T9003"]
    assert info["attack_version"] == "99.0" and info["notice"] == "Test notice."
    by = {t.technique_id: t for t in techs}
    assert by["T9002"].mitigations == ["Account Lockout Policy"]
    assert by["T9001"].detections == ["Detect many ports probed fast."]
    assert "Citation" not in by["T9001"].description and "<code>" not in by["T9001"].description
    desc = by["T9001"].description
    assert "the guide" in desc and "https://x.test" not in desc


def test_clean_text():
    assert clean_text("a (Citation: X) [b](http://y) <i>c</i>") == "a b c"


def test_chunks_stay_small_and_carry_the_technique_header(bundle):
    chunks = chunk_techniques(parse_bundle(bundle)[0], max_chars=300)
    long = [c for c in chunks if c.technique_id == "T9002"]
    assert len(long) > 1
    assert all(len(c.text) <= 300 for c in chunks)
    assert all(c.text.startswith("Password Spraying Test (T9002)") for c in long)
    assert "Mitigations: Account Lockout Policy." in " ".join(c.text for c in long)


def test_tfidf_search_ranks_the_right_technique_and_groups_chunks(bundle, tmp_path):
    techs, info = parse_bundle(bundle)
    idx = build_index(chunk_techniques(techs, 300), "tfidf", info)
    hits = idx.search("many passwords tried against ssh login", k=3)
    assert hits[0].technique_id == "T9002"
    assert len({h.technique_id for h in hits}) == len(hits)   # one hit per technique
    idx.save(tmp_path / "index_tfidf")
    again = VectorIndex.load(tmp_path / "index_tfidf")
    assert [h.technique_id for h in again.search("port scan", 2)] == \
        [h.technique_id for h in idx.search("port scan", 2)]
    with pytest.raises(ValueError):
        idx.search("   ")


class FakeModel:
    """Stands in for the neural model: maps a few words to fixed directions."""
    WORDS = ["port", "password", "flood"]

    def encode(self, texts, **_):
        out = np.array([[t.lower().count(w) + 0.01 for w in self.WORDS] for t in texts], float)
        return out / np.linalg.norm(out, axis=1, keepdims=True)


def test_dense_embedder_and_hybrid_fusion(bundle, tmp_path):
    techs, info = parse_bundle(bundle)
    chunks = chunk_techniques(techs, 300)
    dense = VectorIndex.build(chunks, MiniLMEmbedder(model=FakeModel()), info)
    assert dense.search("flood flood", 1)[0].technique_id == "T9003"
    sparse_idx = VectorIndex.build(chunks, TfidfEmbedder(), info)
    hybrid = HybridIndex(sparse_idx, dense)
    hits = hybrid.search("password login", 3)
    assert hits[0].technique_id == "T9002" and "hybrid" in hybrid.info["embedder"]
    assert hits == sorted(hits, key=lambda h: -h.score)


def test_minilm_is_never_pickled_with_its_model():
    e = MiniLMEmbedder(model=FakeModel())
    assert e.__getstate__()["_model"] is None


def test_missing_index_gives_clear_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="sentinel.rag build"):
        load_searcher(tmp_path, "tfidf")


def test_fetch_refuses_plain_http(tmp_path):
    with pytest.raises(ValueError, match="https"):
        fetch_attack(tmp_path / "x.json", "http://example.test/x.json")


def test_incident_queries_describe_behaviour():
    scan = incident_query({"pattern": "port-scan-like", "alert_count": 500, "distinct_dst_ips": 1,
                           "distinct_dst_ports": 400, "top_target": "10.0.0.5:21",
                           "duration_s": 0})
    assert "400 different ports" in scan and "scanning" in scan
    ssh = incident_query({"pattern": "repeated-single-target", "alert_count": 300,
                          "distinct_dst_ips": 1, "distinct_dst_ports": 1,
                          "top_target": "10.0.0.5:22", "duration_s": 600})
    assert "SSH" in ssh and "password guessing" in ssh and "10 minutes" in ssh
    web = incident_query({"pattern": "repeated-single-target", "alert_count": 300,
                          "distinct_dst_ips": 1, "distinct_dst_ports": 1,
                          "top_target": "10.0.0.5:80", "duration_s": 30})
    assert "deny service" in web
    odd = incident_query({"pattern": "isolated", "alert_count": 1, "distinct_dst_ips": 1,
                          "distinct_dst_ports": 1, "top_target": "garbage", "duration_s": None})
    assert "unknown service" in odd


def test_campaign_query_mentions_two_way_contact():
    import pandas as pd

    camp = {"source_count": 6, "link_reasons": "reverse-direction, shared-target",
            "first_seen": pd.Timestamp("2017-07-07 10:51"),
            "last_seen": pd.Timestamp("2017-07-07 11:02")}
    q = campaign_query(camp, [{"top_target": "203.0.113.9:8080"}] * 5)
    assert "6 hosts" in q and "port 8080" in q and "command and control" in q


def test_metrics():
    hits = [Hit(i + 1, t, t, "", "", 0.0, "") for i, t in enumerate(["A", "B", "C"])]
    assert first_relevant_rank(hits, {"C"}) == 3 and first_relevant_rank(hits, {"Z"}) is None
    s = score_ranks([1, 3, None, 2])
    assert s["hit@1"] == 0.25 and s["hit@3"] == 0.75 and s["mrr@10"] == round((1 + 1/3 + .5) / 4, 3)


def test_evaluate_queries_skips_unmapped_labels(bundle):
    techs, info = parse_bundle(bundle)
    idx = build_index(chunk_techniques(techs), "tfidf", info)
    out = evaluate_queries(idx, [("ports scanned", "PortScan"), ("whatever", "Infiltration")])
    assert out["queries"] == 1 and out["rows"][0]["label"] == "PortScan"


def test_cli_build_and_search(bundle, tmp_path, monkeypatch, capsys):
    from sentinel.rag.__main__ import main

    monkeypatch.setenv("SENTINEL_KNOWLEDGE_DIR", str(tmp_path / "kb"))
    main(["build", "--embedder", "tfidf", "--source", str(bundle)])
    main(["search", "flood of web requests", "-k", "1", "--embedder", "tfidf"])
    out = capsys.readouterr().out
    assert "T9003" in out and "Test notice." in out
