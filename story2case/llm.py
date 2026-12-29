"""Models that drive the agent.

``OpenAICompatibleLLM`` uses OpenAI-style tool calling (OpenAI, Azure OpenAI, Ollama with a
tool-capable model such as llama3.1, vLLM). ``OfflineAgentLLM`` is a deterministic stand-in
that follows the same protocol, reading tool results from the conversation and deciding the
next call with rules from extract.py, so the loop runs in tests with no API key.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from story2case.extract import extract


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON text, exactly as models return it


@dataclass
class AssistantTurn:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict = field(default_factory=dict)

    def as_message(self) -> dict:
        msg: dict = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            msg["tool_calls"] = [{"id": c.id, "type": "function",
                                  "function": {"name": c.name, "arguments": c.arguments}} for c in self.tool_calls]
        return msg


class LLM(Protocol):
    def next(self, messages: list[dict], tools: list[dict]) -> AssistantTurn: ...


class OpenAICompatibleLLM:
    answered_by = "llm"

    def __init__(self, base_url: str, api_key: str, model: str, timeout_s: float = 60.0, max_retries: int = 3,
                 transport: httpx.BaseTransport | None = None):
        self.model, self.retries = model, max_retries
        self._http = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s, transport=transport,
                                  headers={"Authorization": f"Bearer {api_key}"})

    def next(self, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        payload = {"model": self.model, "messages": messages, "tools": tools,
                   "tool_choice": "auto", "temperature": 0}
        for attempt in range(self.retries):
            try:
                r = self._http.post("/chat/completions", json=payload)
                if r.status_code == 429 or r.status_code >= 500:
                    raise httpx.HTTPStatusError("retryable", request=r.request, response=r)
                r.raise_for_status()
                body = r.json()
                msg = body["choices"][0]["message"]
                calls = [ToolCall(c["id"], c["function"]["name"], c["function"].get("arguments") or "{}")
                         for c in msg.get("tool_calls") or []]
                return AssistantTurn(msg.get("content"), calls, body.get("usage", {}))
            except (httpx.TransportError, httpx.HTTPStatusError):
                if attempt == self.retries - 1:
                    raise
                time.sleep(2 ** attempt)
        raise RuntimeError("unreachable")


class OfflineAgentLLM:
    """Deterministic stand-in. Plays the same game as a real model: it only sees the
    conversation (including tool results) and answers with tool calls or a final message."""

    answered_by = "offline"

    def next(self, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        story_id = int(json.loads(messages[-1]["content"])["story_id"]) if messages[-1]["role"] == "user" \
            else _story_id(messages)
        results = _tool_results(messages)

        def call(name: str, args: dict) -> AssistantTurn:
            return AssistantTurn(None, [ToolCall(f"call_{len(messages)}", name, json.dumps(args))])

        if "get_story" not in results:
            return call("get_story", {"story_id": story_id})
        story = results["get_story"][-1]
        if "error" in story:
            return call("request_human_review", {"story_id": story_id, "reason": f"story unreadable: {story['error']}"})
        if "find_existing_case" not in results:
            return call("find_existing_case", {"story_id": story_id})
        existing = results["find_existing_case"][-1]
        if existing.get("exists"):
            return AssistantTurn(f"DUPLICATE: story already has case {existing['case_id']}; nothing created.")

        draft, confidence, notes = extract(story)
        if draft["requested_by"] and "lookup_employee" not in results:
            return call("lookup_employee", {"employee_id": draft["requested_by"]})
        if "lookup_employee" in results and "error" in results["lookup_employee"][-1]:
            notes.append(results["lookup_employee"][-1]["error"])
            confidence = min(confidence, 0.5)

        if "create_case" in results:
            last = results["create_case"][-1]
            if "error" in last:  # the tool rejected the draft: hand it to a human, with the reason
                if "request_human_review" not in results:
                    reason = last["error"] + (": " + "; ".join(last["details"]) if "details" in last else "")
                    return call("request_human_review", {"story_id": story_id, "reason": reason, "draft": draft})
            else:
                return AssistantTurn(f"CREATED: case {last['case_id']}.")
        if "request_human_review" in results:
            review_id = results["request_human_review"][-1]["review_id"]
            return AssistantTurn(f"REVIEW: sent to a human reviewer ({review_id}).")

        if confidence >= 0.75 and draft["requested_by"]:
            return call("create_case", {**draft, "confidence": confidence})
        reason = "; ".join(notes) or f"low confidence {confidence:.2f}"
        return call("request_human_review", {"story_id": story_id, "reason": reason, "draft": draft})


class FallbackLLM:
    """Uses the real model, and if a call fails (rate limit, outage, bad key) finishes the run
    with the offline model instead of failing it. This works mid-run because the offline model
    decides only from the conversation so far, including tool results the real model asked for.
    State is per run: call start_run() first. Not thread-safe; the API runs one agent at a time."""

    def __init__(self, primary: LLM, fallback: LLM):
        self.primary, self.fallback = primary, fallback
        self.answered_by = "llm"
        self.error: str | None = None

    def start_run(self) -> None:
        self.answered_by, self.error = "llm", None

    def next(self, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        if self.answered_by == "llm":
            try:
                return self.primary.next(messages, tools)
            except Exception as e:  # noqa: BLE001 - any provider failure degrades the same way
                self.answered_by, self.error = "offline-fallback", f"{type(e).__name__}: {e}"[:200]
        return self.fallback.next(messages, tools)


def _tool_results(messages: list[dict]) -> dict[str, list[dict]]:
    names = {}
    for m in messages:
        for c in m.get("tool_calls") or []:
            names[c["id"]] = c["function"]["name"]
    out: dict[str, list[dict]] = {}
    for m in messages:
        if m["role"] == "tool":
            out.setdefault(names.get(m["tool_call_id"], "?"), []).append(json.loads(m["content"]))
    return out


def _story_id(messages: list[dict]) -> int:
    for m in messages:
        if m["role"] == "user":
            return int(json.loads(m["content"])["story_id"])
    raise ValueError("no user message with story_id")
