"""Azure DevOps client, OpenAI-compatible tool calling, MCP server and the review API,
all without network access (httpx.MockTransport and in-process clients)."""
import asyncio
import base64
import json

import httpx
from conftest import good_draft
from fastapi.testclient import TestClient

from story2case.ado import AzureDevOpsClient, html_to_text
from story2case.llm import OpenAICompatibleLLM


def test_html_to_text_keeps_structure():
    assert html_to_text("<div>Line&nbsp;one</div><ul><li>a</li><li>b</li></ul>") == "Line one\n- a\n- b"
    assert html_to_text(None) == ""


def test_azure_devops_client_reads_work_item_and_text_attachments():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.setdefault("auth", request.headers["Authorization"])
        if request.url.path.endswith("/_apis/wit/workitems/7"):
            assert request.url.params["api-version"] == "7.1"
            return httpx.Response(200, json={"id": 7, "fields": {
                "System.Title": "Grant access", "System.Description": "<p>Requested by: E20411</p>",
                "Microsoft.VSTS.Common.AcceptanceCriteria": "<ul><li>Done</li></ul>", "System.Tags": "access; urgent"},
                "relations": [
                    {"rel": "AttachedFile", "url": "https://dev.azure.com/org/_apis/wit/attachments/1",
                     "attributes": {"name": "users.csv"}},
                    {"rel": "AttachedFile", "url": "https://dev.azure.com/org/_apis/wit/attachments/2",
                     "attributes": {"name": "screenshot.png"}},
                    {"rel": "System.LinkTypes.Hierarchy-Reverse", "url": "x"}]})
        if request.url.path.endswith("/attachments/1"):
            return httpx.Response(200, text="name,role\nA,viewer\n")
        return httpx.Response(404)

    client = AzureDevOpsClient("https://dev.azure.com/org", "proj", "my-pat", transport=httpx.MockTransport(handler))
    s = client.get(7)
    assert (s.title, s.description, s.acceptance_criteria, s.tags) == (
        "Grant access", "Requested by: E20411", ["Done"], ["access", "urgent"])
    assert [(a.name, a.text) for a in s.attachments] == [("users.csv", "name,role\nA,viewer\n"), ("screenshot.png", "")]
    assert seen["auth"] == "Basic " + base64.b64encode(b":my-pat").decode()


def test_openai_tool_calling_is_parsed():
    def handler(request):
        body = json.loads(request.content)
        assert body["tools"][0]["type"] == "function" and body["tool_choice"] == "auto"
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": None,
            "tool_calls": [{"id": "call_1", "type": "function",
                            "function": {"name": "get_story", "arguments": "{\"story_id\": 1041}"}}]}}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 20}})

    llm = OpenAICompatibleLLM("https://api.example/v1", "k", "m", transport=httpx.MockTransport(handler))
    turn = llm.next([{"role": "user", "content": "{}"}], [{"type": "function", "function": {"name": "get_story"}}])
    assert turn.tool_calls[0].name == "get_story" and json.loads(turn.tool_calls[0].arguments) == {"story_id": 1041}
    assert turn.usage["prompt_tokens"] == 900


def test_mcp_server_exposes_the_same_guarded_tools(ctx):
    from story2case.mcp_server import build_server

    server = build_server(ctx)
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert names == {"get_story", "lookup_employee", "find_existing_case", "create_case", "request_human_review"}
    story = asyncio.run(server.call_tool("get_story", {"story_id": 1050}))
    assert "ABCDE1234F" not in story.content[0].text and "<PAN>" in story.content[0].text
    low = asyncio.run(server.call_tool("create_case", {"draft": good_draft(confidence=0.3)}))
    assert "request_human_review" in low.content[0].text


def test_review_api_human_in_the_loop(monkeypatch):
    from story2case import api

    client = TestClient(api.app)
    run = client.post("/runs/1047").json()
    assert run["outcome"] == "REVIEW" and run["steps"][0]["tool"] == "get_story"
    rid = run["review_id"]
    assert any(r["review_id"] == rid for r in client.get("/reviews").json())

    bad = client.post(f"/reviews/{rid}/approve", json={"reviewer": "E10234", "draft": {"title": "x"}})
    assert bad.status_code == 422
    fixed = good_draft(story_id=1047, case_type="KYC_UPDATE", title="Re-KYC for 40 high-risk customers in Pune",
                       summary="Re-KYC overdue for 40 high-risk customers; requester confirmed by phone.",
                       requested_by="E10234", affected_systems=["Finacle CBS"], priority="P2")
    ok = client.post(f"/reviews/{rid}/approve",
                     json={"reviewer": "E10234", "note": "requester corrected", "draft": fixed})
    assert ok.status_code == 200 and ok.json()["case_id"].startswith("CASE-")
    assert client.post(f"/reviews/{rid}/approve", json={"reviewer": "E10234", "draft": fixed}).status_code == 409
    assert any(c["story_id"] == 1047 for c in client.get("/cases").json())

    other = client.post("/runs/1046").json()["review_id"]
    assert client.post(f"/reviews/{other}/reject", json={"reviewer": "E10234", "note": "duplicate of INC-1"}
                       ).json()["status"] == "REJECTED"
