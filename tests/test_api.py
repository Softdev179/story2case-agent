"""API tests for the deployed demo: stories, submitted stories, fallback, CORS, rate limits."""
import pytest
from fastapi.testclient import TestClient

from story2case import api
from story2case.agent import Agent
from story2case.llm import AssistantTurn, FallbackLLM, OfflineAgentLLM, ToolCall
from story2case.ratelimit import RateLimiter
from story2case.runtime import build_context

client = TestClient(api.app)

CUSTOM = {
    "title": "Grant read-only access to Loan Origination System",
    "description": "Two new credit analysts need read-only access to the Loan Origination System. "
                   "Requested by: E20411. Systems: Loan Origination System. Priority: Medium.",
    "acceptance_criteria": ["Both analysts can log in read-only"],
    "tags": ["access"],
}


def test_health_and_info():
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/info").json()["max_steps"] >= 1


def test_lists_sample_stories():
    stories = client.get("/stories").json()
    assert {1041, 1048} <= {s["id"] for s in stories}
    assert client.get("/stories/1041").json()["title"].startswith("Update registered address")
    assert client.get("/stories/123").status_code == 404


def test_submitted_story_can_be_run_end_to_end():
    created = client.post("/stories", json=CUSTOM)
    assert created.status_code == 201
    sid = created.json()["id"]
    assert sid >= 9001
    assert any(s["id"] == sid and s["custom"] for s in client.get("/stories").json())
    run = client.post(f"/runs/{sid}").json()
    assert run["outcome"] in ("CREATED", "REVIEW")
    assert run["answered_by"] == "offline"
    assert run["steps"][0]["tool"] == "get_story"


def test_story_validation_rejects_tiny_input():
    assert client.post("/stories", json={"title": "x", "description": "short"}).status_code == 422


def test_cors_preflight():
    r = client.options("/runs/1041", headers={"Origin": "https://ui.onrender.com",
                                              "Access-Control-Request-Method": "POST"})
    assert r.status_code == 200 and "access-control-allow-origin" in r.headers


def test_runs_are_rate_limited():
    real, api.limiter = api.limiter, RateLimiter(1)
    try:
        h = {"X-Forwarded-For": "203.0.113.5"}
        codes = [client.post("/runs/1042", headers=h).status_code for _ in range(2)]
    finally:
        api.limiter = real
    assert codes == [200, 429]


class Broken:
    def next(self, messages, tools):
        raise RuntimeError("429 Too Many Requests")


class FailsAfterFirstCall:
    """Real model that asks for get_story, then hits a rate limit: the run must still finish."""

    def __init__(self):
        self.calls = 0

    def next(self, messages, tools):
        self.calls += 1
        if self.calls == 1:
            return AssistantTurn(None, [ToolCall("call_x", "get_story", '{"story_id": 1042}')])
        raise RuntimeError("429 Too Many Requests")


@pytest.mark.parametrize("primary", [Broken, FailsAfterFirstCall])
def test_fallback_finishes_run_with_same_outcome_as_offline(primary):
    offline = Agent(OfflineAgentLLM(), build_context()).run(1042)
    llm = FallbackLLM(primary(), OfflineAgentLLM())
    degraded = Agent(llm, build_context()).run(1042)
    assert degraded.answered_by == "offline-fallback"
    assert degraded.outcome == offline.outcome
    assert "429" in llm.error


def test_fallback_state_resets_between_runs():
    class Healthy:
        def next(self, messages, tools):
            return OfflineAgentLLM().next(messages, tools)

    llm = FallbackLLM(Broken(), OfflineAgentLLM())
    Agent(llm, build_context()).run(1042)
    llm.primary = Healthy()
    assert Agent(llm, build_context()).run(1043).answered_by == "llm"


def test_root_describes_the_service():
    body = client.get("/").json()
    assert body["service"] == "story2case agent API" and body["try_it"].endswith("#story")
