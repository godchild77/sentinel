"""Language-model clients. Both speak the same message format (Anthropic Messages API).

ClaudeClient   the real thing: calls the Claude API. PAID per token. Needs the environment
               variable ANTHROPIC_API_KEY (never put the key in code or git). Model is set by
               SENTINEL_LLM_MODEL (default claude-haiku-5-5, the cheapest current model).
OpenAICompatClient  FREE options that speak the OpenAI "chat completions" format:
               ollama      a model running on your own laptop (no key, no limits, data stays local)
               groq        hosted free tier (needs GROQ_API_KEY; rate-limited)
               openrouter  hosted free models (needs OPENROUTER_API_KEY; rate-limited)
               Our messages use the Anthropic format internally; this client translates.
OfflineClient  a FREE, deterministic, rule-based stand-in. It calls the same tools in a fixed order
               and writes a report from simple rules. It is not AI; it exists so the whole workflow,
               the API and the tests run without a key, and as a BASELINE: if Claude cannot beat
               these rules, it is not adding value.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from sentinel.rag.queries import incident_query

DEFAULT_MODEL = "claude-haiku-5-5"


@dataclass
class LLMResponse:
    content: list[dict]
    stop_reason: str
    usage: dict = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})


class ClaudeClient:
    name = "claude"

    def __init__(self, model: str = DEFAULT_MODEL, max_tokens: int = 2000, client=None):
        self.model = model
        self.max_tokens = max_tokens
        if client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise ImportError('The Claude client needs:  pip install -e ".[agent]"') from exc
            client = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY from the environment
        self._client = client

    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        resp = self._client.messages.create(
            model=self.model, max_tokens=self.max_tokens, system=system, messages=messages,
            tools=tools, tool_choice={"type": "auto", "disable_parallel_tool_use": True},
        )
        # keep every block (including any thinking blocks) so it can be sent back unchanged
        blocks = [b.model_dump(exclude_none=True) for b in resp.content]
        usage = {"input_tokens": int(getattr(resp.usage, "input_tokens", 0) or 0),
                 "output_tokens": int(getattr(resp.usage, "output_tokens", 0) or 0)}
        return LLMResponse(blocks, str(resp.stop_reason), usage)


PROVIDERS = {
    # name: (base URL, environment variable holding the key or None, default model)
    "ollama": ("http://localhost:11434/v1", None, "qwen3:8b"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "openrouter/free"),
}


def to_openai_messages(system: str, messages: list[dict]) -> list[dict]:
    """Anthropic-style conversation -> OpenAI chat messages."""
    out = [{"role": "system", "content": system}]
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            out.append({"role": m["role"], "content": content})
            continue
        if m["role"] == "assistant":
            text = "".join(b.get("text", "") for b in content if b.get("type") == "text")
            calls = [{"id": b["id"], "type": "function",
                      "function": {"name": b["name"], "arguments": json.dumps(b.get("input", {}))}}
                     for b in content if b.get("type") == "tool_use"]
            msg = {"role": "assistant", "content": text or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        else:
            for b in content:
                if b.get("type") == "tool_result":
                    body = str(b.get("content", ""))
                    out.append({"role": "tool", "tool_call_id": b["tool_use_id"],
                                "content": ("ERROR: " + body) if b.get("is_error") else body})
                elif b.get("type") == "text":
                    out.append({"role": "user", "content": b["text"]})
    return out


def to_openai_tools(tools: list[dict]) -> list[dict]:
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["input_schema"]}} for t in tools]


class OpenAICompatClient:
    """Free LLMs through the OpenAI-compatible chat API (Ollama, Groq, OpenRouter, ...)."""

    def __init__(self, provider: str, model: str | None = None, base_url: str | None = None,
                 max_tokens: int = 2000, timeout: float = 180.0, transport=None,
                 max_retries: int = 4, sleep=None, temperature: float | None = 0.0):
        import httpx

        if provider not in PROVIDERS:
            raise ValueError(f"Unknown provider {provider!r}; choose {', '.join(PROVIDERS)}")
        default_url, key_var, default_model = PROVIDERS[provider]
        self.name, self.model = provider, model or default_model
        self.max_tokens = max_tokens
        headers = {"Content-Type": "application/json"}
        if key_var:
            import os

            key = os.environ.get(key_var)
            if not key:
                raise RuntimeError(f"Set {key_var} in this terminal first (never in code)")
            headers["Authorization"] = f"Bearer {key}"
        self._http = httpx.Client(base_url=base_url or default_url, headers=headers,
                                  timeout=timeout, transport=transport)
        self._n = 0
        self.max_retries = max_retries
        self.temperature = temperature   # 0 = least random; runs still are not fully repeatable
        import time

        self._sleep = sleep or time.sleep

    def _post(self, body: dict):
        """POST with polite retries: free tiers answer 429 (too many requests) when a per-minute
        limit is hit. We wait (Retry-After header if given, else 5, 10, 20, 40 s) and try again."""
        for attempt in range(self.max_retries + 1):
            try:
                r = self._http.post("/chat/completions", json=body)
            except Exception as exc:   # connection refused, timeout ...
                raise RuntimeError(f"{self.name} is not reachable: {exc}. For Ollama, is it "
                                   "running (ollama serve) and is the model pulled?") from exc
            if r.status_code not in (429, 503) or attempt == self.max_retries:
                return r
            try:
                wait = float(r.headers.get("retry-after", ""))
            except ValueError:
                wait = 5.0 * 2 ** attempt
            wait = min(max(wait, 1.0), 90.0)
            import logging

            logging.getLogger(__name__).warning("%s rate limit (HTTP %s); waiting %.0f s",
                                                self.name, r.status_code, wait)
            self._sleep(wait)
        return r

    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        body = {"model": self.model, "max_tokens": self.max_tokens,
                "messages": to_openai_messages(system, messages), "tools": to_openai_tools(tools)}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        r = self._post(body)
        if r.status_code == 429:
            raise RuntimeError(f"{self.name} rate limit still exceeded after retries (free-tier "
                               f"daily or per-minute cap?): {r.text[:200]}")
        if r.status_code == 400 and "tool_use_failed" in r.text:
            # The model produced a malformed tool call (for example a tool named "json") and the
            # provider refused it. Hand the reason back to the agent as text so it can try again,
            # instead of ending the whole investigation.
            try:
                reason = r.json()["error"]["message"][:300]
            except (ValueError, KeyError, TypeError):
                reason = r.text[:300]
            return LLMResponse([{"type": "text", "text": f"[provider rejected my tool call: "
                                                         f"{reason}]"}], "tool_use_failed")
        if r.status_code >= 400:
            raise RuntimeError(f"{self.name} error {r.status_code}: {r.text[:300]}")
        data = r.json()
        msg = data["choices"][0]["message"]
        blocks: list[dict] = []
        if msg.get("content"):
            blocks.append({"type": "text", "text": msg["content"]})
        for call in msg.get("tool_calls") or []:
            self._n += 1
            fn = call.get("function", {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                args = {"_unparsable_arguments": str(fn.get("arguments"))[:500]}
            blocks.append({"type": "tool_use", "id": call.get("id") or f"call_{self._n}",
                           "name": fn.get("name", ""), "input": args if isinstance(args, dict)
                           else {"value": args}})
        usage = data.get("usage") or {}
        return LLMResponse(blocks or [{"type": "text", "text": ""}],
                           data["choices"][0].get("finish_reason") or "",
                           {"input_tokens": int(usage.get("prompt_tokens") or 0),
                            "output_tokens": int(usage.get("completion_tokens") or 0)})


def _tool_history(messages: list[dict]) -> dict[str, dict]:
    """name -> parsed result of the most recent successful call of that tool."""
    names: dict[str, str] = {}
    out: dict[str, dict] = {}
    for m in messages:
        if not isinstance(m.get("content"), list):
            continue
        for b in m["content"]:
            if b.get("type") == "tool_use":
                names[b["id"]] = b["name"]
            elif b.get("type") == "tool_result" and not b.get("is_error"):
                try:
                    out[names.get(b["tool_use_id"], "?")] = json.loads(b["content"])
                except (TypeError, ValueError):
                    out[names.get(b["tool_use_id"], "?")] = {"text": b["content"]}
    return out


class OfflineClient:
    name = "offline"
    model = "rules-v1"

    def __init__(self):
        self._n = 0

    def _call(self, name: str, args: dict) -> LLMResponse:
        self._n += 1
        return LLMResponse([{"type": "tool_use", "id": f"offline_{self._n}", "name": name,
                             "input": args}], "tool_use")

    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        incident_id = int(re.search(r"incident (\d+)", messages[0]["content"]).group(1))
        seen = _tool_history(messages)
        if "get_detector_info" not in seen:
            return self._call("get_detector_info", {})
        if "get_incident" not in seen:
            return self._call("get_incident", {"incident_id": incident_id})
        inc = seen["get_incident"]
        if "get_alerts" not in seen:
            return self._call("get_alerts", {"incident_id": incident_id, "limit": 10})
        if inc.get("campaign_id") and "get_campaign" not in seen:
            return self._call("get_campaign", {"campaign_id": inc["campaign_id"]})
        if "search_knowledge" not in seen:
            return self._call("search_knowledge", {"query": incident_query(inc), "k": 5})
        return self._call("submit_report", self._report(incident_id, inc, seen))

    @staticmethod
    def _report(incident_id: int, inc: dict, seen: dict) -> dict:
        n, pattern = int(inc["alert_count"]), inc["pattern"]
        camp = seen.get("get_campaign")
        if pattern in ("port-scan-like", "host-sweep-like"):
            verdict, conf = "likely_malicious", "high" if n >= 100 else "medium"
        elif pattern == "repeated-single-target" and n >= 50:
            verdict, conf = "likely_malicious", "high" if n >= 500 else "medium"
        elif camp and "reverse-direction" in camp.get("link_reasons", "") and \
                "shared-target" in camp.get("link_reasons", ""):
            verdict, conf = "likely_malicious", "medium"
        elif n < 3 and float(inc["max_score"]) < 0.8:
            verdict, conf = "likely_benign", "low"
        else:
            verdict, conf = "uncertain", "low"
        alerts = seen["get_alerts"]
        evidence = [
            {"claim": f"{n} alerts from {inc['src_ip']} to {inc['distinct_dst_ips']} host(s) and "
                      f"{inc['distinct_dst_ports']} port(s); pattern {pattern}",
             "source": "incident", "ref": f"incident {incident_id}"},
            {"claim": f"alert scores {alerts['score']['min']}-{alerts['score']['max']} "
                      f"(mean {alerts['score']['mean']}); top ports {alerts['top_dst_ports'][:3]}",
             "source": "alerts", "ref": f"incident {incident_id}"},
        ]
        if camp:
            claim = (f"part of a campaign of {camp['incident_count']} incidents from "
                     f"{camp['source_count']} sources ({camp['link_reasons']})")
            evidence.append({"claim": claim, "source": "campaign",
                             "ref": f"campaign {camp['campaign_id']}"})
        hits = seen["search_knowledge"]["results"][:2] if verdict != "likely_benign" else []
        techniques = [{"technique_id": h["technique_id"], "name": h["name"],
                       "why": "closest match to the incident's behaviour in the knowledge search"}
                      for h in hits]
        for h in hits:
            evidence.append({"claim": f"behaviour resembles {h['name']}", "source": "knowledge",
                             "ref": h["technique_id"]})
        steps = [{"action": f"Review the alerts of incident {incident_id} with host and service "
                            f"logs on {inc['top_target']} to confirm what happened",
                  "kind": "investigate", "requires_human_approval": False}]
        if verdict == "likely_malicious":
            steps.append({"action": f"Consider blocking {inc['src_ip']} at the perimeter if the "
                                    "review confirms the activity", "kind": "contain",
                          "requires_human_approval": True})
            steps.append({"action": "Inform the owner of the targeted host", "kind": "notify",
                          "requires_human_approval": False})
        return {
            "incident_id": incident_id, "verdict": verdict, "confidence": conf,
            "summary": (f"Rule-based assessment of incident {incident_id}: {n} alerts from "
                        f"{inc['src_ip']}, pattern {pattern}. Verdict {verdict} ({conf} "
                        "confidence) from fixed rules on counts and pattern, not from reasoning."),
            "evidence": evidence, "techniques": techniques, "recommended_steps": steps,
            "open_questions": ["Is the source a known internal scanner, test tool or service?"],
            "caveats": ["Offline rule-based report (no language model).",
                        "Detector scores are not probabilities; flow data has no payloads."],
        }


def make_llm(mode: str, model: str | None = None):
    if mode == "offline":
        return OfflineClient()
    if mode == "claude":
        return ClaudeClient(model or DEFAULT_MODEL)
    if mode in PROVIDERS:
        return OpenAICompatClient(mode, model)
    raise ValueError(f"Unknown LLM mode {mode!r}; choose offline, claude, {', '.join(PROVIDERS)}")


LLM_CHOICES = ["offline", "ollama", "groq", "openrouter", "claude"]
