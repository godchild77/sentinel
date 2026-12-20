"""Agent tests: SYNTHETIC incidents, a tiny synthetic knowledge base and fake language models."""
import json
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from sentinel.agent.__main__ import main as agent_main
from sentinel.agent.__main__ import summarize
from sentinel.agent.graph import ALL_TOOLS, run_investigation
from sentinel.agent.llm import ClaudeClient, LLMResponse, OfflineClient
from sentinel.agent.report import validate_report
from sentinel.agent.tools import TOOL_SPECS, ToolBox, ToolError
from sentinel.rag.attack import chunk_techniques, parse_bundle
from sentinel.rag.index import build_index
from sentinel.service.db import (
    Incident,
    init_db,
    insert_alerts,
    make_engine,
    make_session_factory,
    rebuild_incidents,
)

T = pd.Timestamp("2017-07-07 10:00")
LABELS = ("PortScan", "DoS Hulk", "Bot", "BENIGN")


@pytest.fixture
def session():
    rows = []

    def add(src, sec, dst, port, score, label):
        rows.append(dict(ts=T + pd.Timedelta(seconds=sec), src_ip=src, dst_ip=dst, dst_port=port,
                         score=score, threshold=0.5, model_name="rf", true_label=label,
                         is_attack=label != "BENIGN"))
    for i in range(120):
        add("10.0.0.1", i % 40, "10.0.0.50", 1000 + i, 0.99, "PortScan")     # incident 1
    for i in range(80):
        add("10.0.0.2", 5000 + i, "10.0.0.50", 80, 0.97, "DoS Hulk")         # incident 2
    add("10.0.0.3", 9000, "93.184.216.34", 80, 0.6, "BENIGN")                 # incident 3
    for j, b in enumerate(["10.0.1.5", "10.0.1.6"]):                          # incidents 4-6
        for i in range(5):
            add(b, 20000 + 60 * i + j, "203.0.113.9", 8080, 0.95, "Bot")
    for i in range(4):
        add("203.0.113.9", 20030 + 60 * i, "10.0.1.5", 4000 + i, 0.9, "Bot")
    engine = make_engine("sqlite://")
    init_db(engine)
    s = make_session_factory(engine)()
    insert_alerts(s, pd.DataFrame(rows))
    rebuild_incidents(s)
    yield s
    s.close()


@pytest.fixture
def searcher(tmp_path):
    texts = [("T1046", "Network Service Discovery", "scan many ports of a host to find services"),
             ("T1499", "Endpoint Denial of Service", "flood a web server with requests to deny "
                                                     "service and exhaust resources"),
             ("T1071", "Application Layer Protocol", "hosts contact a remote command and control "
                                                     "server over web protocols"),
             ("T1110", "Brute Force", "many password guessing attempts against login services")]
    objs = [{"type": "attack-pattern", "id": f"a{i}", "name": n, "description": d,
             "kill_chain_phases": [{"kill_chain_name": "mitre-attack", "phase_name": "x"}],
             "external_references": [{"source_name": "mitre-attack", "external_id": t}]}
            for i, (t, n, d) in enumerate(texts)]
    path = tmp_path / "b.json"
    path.write_text(json.dumps({"objects": objs}))
    techs, info = parse_bundle(path)
    return build_index(chunk_techniques(techs), "tfidf", info)


def _ids(session):
    inc = {i.src_ip: i.id for i in session.query(Incident).all()}
    return inc["10.0.0.1"], inc["10.0.0.2"], inc["10.0.0.3"], inc["10.0.1.5"]


def test_offline_agent_completes_grounded_reports(session, searcher):
    scan, flood, benign, bot = _ids(session)
    r = run_investigation(session, scan, OfflineClient(), searcher)
    assert r["status"] == "completed" and r["report"]["verdict"] == "likely_malicious"
    assert r["report"]["techniques"][0]["technique_id"] == "T1046"
    assert [c["tool"] for c in r["tool_calls"]][:3] == ["get_detector_info", "get_incident",
                                                        "get_alerts"]
    assert run_investigation(session, flood, OfflineClient(), searcher)["report"]["verdict"] \
        == "likely_malicious"
    b = run_investigation(session, benign, OfflineClient(), searcher)["report"]
    assert b["verdict"] == "likely_benign" and b["techniques"] == []
    bot_run = run_investigation(session, bot, OfflineClient(), searcher)
    assert "get_campaign" in [c["tool"] for c in bot_run["tool_calls"]]
    assert all(s["requires_human_approval"] for s in bot_run["report"]["recommended_steps"]
               if s["kind"] == "contain")


def test_tools_never_reveal_ground_truth(session, searcher):
    scan, _, _, bot = _ids(session)
    tb = ToolBox(session, searcher)
    camp = session.get(Incident, bot).campaign_id
    outputs = [tb.run("get_incident", {"incident_id": scan}),
               tb.run("get_alerts", {"incident_id": scan, "limit": 20}),
               tb.run("get_campaign", {"campaign_id": camp}),
               tb.run("find_related", {"ip": "203.0.113.9"}),
               tb.run("find_related", {"ip": "10.0.0.50"}),
               tb.run("get_detector_info", {}),
               tb.run("search_knowledge", {"query": "port scan"})]
    blob = " ".join(outputs)
    assert "true_label" not in blob and "is_attack" not in blob
    assert not any(label in blob for label in LABELS)


def test_tool_errors(session, searcher):
    tb = ToolBox(session, searcher)
    with pytest.raises(ToolError):
        tb.run("get_incident", {"incident_id": 999})
    with pytest.raises(ToolError):
        tb.run("delete_everything", {})
    with pytest.raises(ToolError, match="not available"):
        ToolBox(session, None).run("search_knowledge", {"query": "x y z"})
    assert {t["name"] for t in ALL_TOOLS} == {t["name"] for t in TOOL_SPECS} | {"submit_report"}


def _good(incident_id, technique="T1046"):
    return {"incident_id": incident_id, "verdict": "likely_malicious", "confidence": "medium",
            "summary": "s", "evidence": [{"claim": "c", "source": "incident",
                                          "ref": f"incident {incident_id}"}],
            "techniques": [{"technique_id": technique, "name": "n", "why": "w"}],
            "recommended_steps": [{"action": "Review logs", "kind": "investigate",
                                   "requires_human_approval": False}]}


def test_validation_rules():
    seen_t, seen_r = {"T1046"}, {"incident 7"}
    rep, probs = validate_report(_good(7), 7, seen_t, seen_r)
    assert rep is not None and probs == []
    assert validate_report(_good(7, "T1499"), 7, seen_t, seen_r)[1]          # not retrieved
    assert validate_report(_good(7), 8, seen_t, seen_r)[1]                   # wrong incident
    bad = _good(7)
    bad["evidence"][0]["ref"] = "incident 99"
    assert "no tool returned" in validate_report(bad, 7, seen_t, seen_r)[1][0]
    bad = _good(7)
    bad["recommended_steps"] = [{"action": "Block 10.0.0.1 at the firewall",
                                 "kind": "investigate", "requires_human_approval": False}]
    assert "human" in validate_report(bad, 7, seen_t, seen_r)[1][0]
    bad = _good(7)
    bad["summary"] = "We have blocked the attacker."
    assert "claims an action" in validate_report(bad, 7, seen_t, seen_r)[1][0]
    bad = _good(7)
    bad["verdict"] = "definitely evil"
    rep, probs = validate_report(bad, 7, seen_t, seen_r)
    assert rep is None and probs[0].startswith("schema")


class ScriptLLM:
    """Plays back a fixed list of responses (one per model turn)."""
    name, model = "script", "script"

    def __init__(self, steps):
        self.steps, self.i = steps, 0

    def complete(self, system, messages, tools):
        self.last_messages = messages
        step = self.steps[min(self.i, len(self.steps) - 1)]
        self.i += 1
        if isinstance(step, str):
            return LLMResponse([{"type": "text", "text": step}], "end_turn")
        name, args = step
        return LLMResponse([{"type": "tool_use", "id": f"t{self.i}", "name": name,
                             "input": args}], "tool_use", {"input_tokens": 10, "output_tokens": 5})


def test_rejected_report_gets_one_retry_then_succeeds(session, searcher):
    scan = _ids(session)[0]
    llm = ScriptLLM([("get_incident", {"incident_id": scan}),
                     ("search_knowledge", {"query": "port scanning"}),
                     ("submit_report", _good(scan, "T9999")),
                     "thinking out loud",
                     ("submit_report", _good(scan))])
    r = run_investigation(session, scan, llm, searcher)
    assert r["status"] == "completed" and r["usage"]["input_tokens"] == 40
    errors = [b for m in r["transcript"] if isinstance(m["content"], list)
              for b in m["content"] if b.get("is_error")]
    assert "T9999" in errors[0]["content"]
    assert any(m["content"].startswith("Use the tools, then call submit_report")
               for m in r["transcript"] if isinstance(m["content"], str))


def test_repeatedly_bad_reports_are_rejected(session, searcher):
    scan = _ids(session)[0]
    llm = ScriptLLM([("submit_report", _good(scan, "T9999"))])
    r = run_investigation(session, scan, llm, searcher, max_rejections=1)
    assert r["status"] == "rejected" and r["report"] is None and r["problems"]


def test_step_budget_is_enforced(session, searcher):
    llm = ScriptLLM([("get_detector_info", {})])
    r = run_investigation(session, _ids(session)[0], llm, searcher, max_steps=3)
    assert r["status"] == "budget_exceeded" and r["steps"] == 3


def test_bad_tool_input_becomes_a_tool_error_not_a_crash(session, searcher):
    scan = _ids(session)[0]
    llm = ScriptLLM([("get_incident", {"wrong": 1}), ("get_incident", {"incident_id": 999}),
                     ("get_incident", {"incident_id": scan}), ("submit_report", _good(scan))])
    r = run_investigation(session, scan, llm, searcher)
    assert r["status"] == "rejected"   # its report cites T1046 without searching for it
    assert "T1046" in r["problems"][0]
    errors = [b for m in r["transcript"] if isinstance(m["content"], list)
              for b in m["content"] if b.get("is_error")]
    assert len(errors) >= 2


def test_claude_client_sends_tools_and_converts_response():
    calls = {}

    class Block(SimpleNamespace):
        def model_dump(self, exclude_none=True):
            return dict(self.__dict__)

    class Messages:
        def create(self, **kw):
            calls.update(kw)
            return SimpleNamespace(
                content=[Block(type="tool_use", id="x", name="get_incident",
                               input={"incident_id": 1})],
                stop_reason="tool_use", usage=SimpleNamespace(input_tokens=120,
                                                              output_tokens=30))

    client = ClaudeClient(model="claude-haiku-5-5", client=SimpleNamespace(messages=Messages()))
    resp = client.complete("sys", [{"role": "user", "content": "hi"}], ALL_TOOLS)
    assert calls["model"] == "claude-haiku-5-5" and calls["system"] == "sys"
    assert calls["tool_choice"]["disable_parallel_tool_use"] is True
    assert resp.content[0]["name"] == "get_incident" and resp.usage["input_tokens"] == 120


def test_paid_runs_need_an_explicit_flag(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="allow-paid"):
        agent_main(["investigate", "1", "--llm", "claude"])
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY"):
        agent_main(["investigate", "1", "--llm", "claude", "--allow-paid"])


def test_summary_metrics():
    df = pd.DataFrame([
        {"truth": "attack", "status": "completed", "verdict": "likely_malicious",
         "technique_hit": True},
        {"truth": "attack", "status": "completed", "verdict": "uncertain", "technique_hit": False},
        {"truth": "benign", "status": "completed", "verdict": "likely_benign",
         "technique_hit": None},
        {"truth": "benign", "status": "completed", "verdict": "likely_malicious",
         "technique_hit": None},
    ])
    s = summarize(df)
    assert s["decisive_share"] == 0.75 and s["accuracy_when_decisive"] == round(2 / 3, 3)
    assert s["attack_called_malicious"] == 0.5 and s["benign_called_malicious"] == 0.5
    assert s["technique_hit_rate"] == 0.5


def test_api_investigation_endpoints(session, searcher, tmp_path):
    from sentinel.api.main import create_app
    from sentinel.service.settings import ServiceSettings

    engine = session.get_bind()
    st = ServiceSettings(database_url="sqlite://", model_path=tmp_path / "none.joblib",
                         pipeline_path=tmp_path / "none.joblib", api_key=None, max_batch=50)
    c = TestClient(create_app(st, engine=engine, searcher=searcher, llm=OfflineClient()))
    scan = _ids(session)[0]
    r = c.post(f"/incidents/{scan}/investigate").json()
    assert r["status"] == "completed" and r["report"]["verdict"] == "likely_malicious"
    assert c.get(f"/incidents/{scan}/investigations").json()[0]["id"] == r["id"]
    full = c.get(f"/investigations/{r['id']}?trace=true").json()
    assert full["trace"]["tool_calls"][0]["tool"] == "get_detector_info"
    assert c.post("/incidents/999/investigate").status_code == 404
    assert c.get("/investigations/999").status_code == 404


# ---- free OpenAI-compatible providers (Ollama / Groq / OpenRouter), simulated server -------------
def _fake_openai_server(incident_id, seen_bodies):
    import httpx

    script = [("get_incident", {"incident_id": incident_id}),
              ("search_knowledge", {"query": "one host scanning many ports"}),
              ("submit_report", _good(incident_id))]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_bodies.append({"body": body, "headers": dict(request.headers)})
        turn = sum(1 for m in body["messages"] if m["role"] == "assistant")
        name, args = script[min(turn, len(script) - 1)]
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": f"c{turn}", "type": "function",
                                "function": {"name": name, "arguments": json.dumps(args)}}]}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20}})
    return httpx.MockTransport(handler)


def test_free_openai_compatible_client_runs_the_whole_agent(session, searcher):
    from sentinel.agent.llm import OpenAICompatClient

    scan = _ids(session)[0]
    bodies = []
    llm = OpenAICompatClient("ollama", transport=_fake_openai_server(scan, bodies))
    r = run_investigation(session, scan, llm, searcher)
    assert r["status"] == "completed" and r["llm"] == "ollama" and r["model"] == "qwen3:8b"
    assert r["usage"] == {"input_tokens": 300, "output_tokens": 60}
    last = bodies[-1]["body"]
    assert last["messages"][0]["role"] == "system"
    assert [m["role"] for m in last["messages"]][-1] == "tool"      # tool results translated
    assert last["tools"][0]["type"] == "function"
    assert "authorization" not in bodies[0]["headers"]              # Ollama needs no key


def test_hosted_free_tier_needs_its_key(monkeypatch):
    from sentinel.agent.llm import OpenAICompatClient

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        OpenAICompatClient("groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    bodies = []
    c = OpenAICompatClient("groq", transport=_fake_openai_server(1, bodies))
    c.complete("sys", [{"role": "user", "content": "Investigate incident 1."}], ALL_TOOLS)
    assert bodies[0]["headers"]["authorization"] == "Bearer test-key"


def test_unreachable_local_model_gives_a_clear_error():
    import httpx

    from sentinel.agent.llm import OpenAICompatClient

    def refuse(request):
        raise httpx.ConnectError("connection refused")

    c = OpenAICompatClient("ollama", transport=httpx.MockTransport(refuse))
    with pytest.raises(RuntimeError, match="ollama serve"):
        c.complete("sys", [{"role": "user", "content": "x"}], ALL_TOOLS)


def test_bad_json_arguments_become_a_tool_error_not_a_crash():
    import httpx

    from sentinel.agent.llm import OpenAICompatClient

    def handler(request):
        return httpx.Response(200, json={"choices": [{"finish_reason": "tool_calls", "message": {
            "content": None, "tool_calls": [{"id": "z", "type": "function", "function": {
                "name": "get_incident", "arguments": "{not json"}}]}}]})

    resp = OpenAICompatClient("ollama", transport=httpx.MockTransport(handler)).complete(
        "s", [{"role": "user", "content": "x"}], ALL_TOOLS)
    assert "_unparsable_arguments" in resp.content[0]["input"]


def test_rate_limit_is_retried_then_succeeds():
    import httpx

    from sentinel.agent.llm import OpenAICompatClient

    calls, waits = {"n": 0}, []

    def handler(request):
        calls["n"] += 1
        if calls["n"] <= 2:
            return httpx.Response(429, headers={"retry-after": "3"}, json={"error": "slow down"})
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
            "content": "ok"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    c = OpenAICompatClient("ollama", transport=httpx.MockTransport(handler), sleep=waits.append)
    resp = c.complete("s", [{"role": "user", "content": "x"}], ALL_TOOLS)
    assert resp.content[0]["text"] == "ok" and waits == [3.0, 3.0] and calls["n"] == 3


def test_rate_limit_gives_up_with_a_clear_message():
    import httpx

    from sentinel.agent.llm import OpenAICompatClient

    c = OpenAICompatClient("ollama", max_retries=2, sleep=lambda s: None,
                           transport=httpx.MockTransport(lambda r: httpx.Response(429, text="no")))
    with pytest.raises(RuntimeError, match="rate limit"):
        c.complete("s", [{"role": "user", "content": "x"}], ALL_TOOLS)


def test_provider_rejected_tool_call_is_handed_back_not_fatal():
    import httpx

    from sentinel.agent.llm import OpenAICompatClient

    err = {"error": {"message": "attempted to call tool 'json' which was not in request.tools",
                     "code": "tool_use_failed"}}
    c = OpenAICompatClient("ollama", transport=httpx.MockTransport(
        lambda r: httpx.Response(400, json=err)))
    resp = c.complete("s", [{"role": "user", "content": "x"}], ALL_TOOLS)
    assert resp.stop_reason == "tool_use_failed" and "'json'" in resp.content[0]["text"]


def test_temperature_zero_is_sent_by_default():
    import httpx

    from sentinel.agent.llm import OpenAICompatClient

    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                                                      "message": {"content": "ok"}}]})
    OpenAICompatClient("ollama", transport=httpx.MockTransport(handler)).complete(
        "s", [{"role": "user", "content": "x"}], ALL_TOOLS)
    assert seen[0]["temperature"] == 0.0
