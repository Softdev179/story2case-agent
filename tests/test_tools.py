import json

from conftest import good_draft

from story2case.tools import TOOLS, execute, openai_tool_specs


def test_get_story_masks_pii_before_the_model_sees_it(ctx):
    out = execute(ctx, "get_story", {"story_id": 1050})
    text = json.dumps(out)
    assert "ABCDE1234F" not in text and "9876543210" not in text and "123456789012345" not in text
    assert "<PAN>" in out["description"] and ctx.pii_seen["PAN"] == 2
    assert out["attachments"][0]["name"] == "pan_letter.txt"


def test_create_case_happy_path_and_idempotency(ctx):
    first = execute(ctx, "create_case", good_draft())
    assert first["created"] is True and first["case_id"].startswith("CASE-")
    again = execute(ctx, "create_case", good_draft(title="Same story, retried by the agent"))
    assert again["created"] is False and again["case_id"] == first["case_id"]


def test_create_case_rejects_low_confidence(ctx):
    out = execute(ctx, "create_case", good_draft(confidence=0.6))
    assert "request_human_review" in out["error"]
    assert ctx.cases.find_by_story(1042) is None


def test_create_case_schema_errors_are_returned_not_raised(ctx):
    out = execute(ctx, "create_case", good_draft(affected_systems=["SAP HR"], priority="URGENT", requested_by="bob"))
    assert out["error"] == "invalid arguments"
    details = " ".join(out["details"])
    assert "SAP HR" in details and "priority" in details and "requested_by" in details


def test_create_case_checks_requester_and_attachments(ctx):
    assert "not an active employee" in execute(ctx, "create_case", good_draft(requested_by="E70888"))["error"]
    assert "not an active employee" in execute(ctx, "create_case", good_draft(requested_by="E99999"))["error"]
    out = execute(ctx, "create_case", good_draft(attachments=["secret.pdf"]))
    assert "not on the story" in out["error"]


def test_bad_tool_calls_become_errors(ctx):
    assert "unknown tool" in execute(ctx, "delete_everything", {})["error"]
    assert "not valid JSON" in execute(ctx, "get_story", "{story_id: 1}")["error"]
    assert "does not exist" in execute(ctx, "get_story", {"story_id": 9999})["error"]


def test_tool_schemas_are_flat_and_complete():
    specs = {s["function"]["name"]: s["function"] for s in openai_tool_specs()}
    assert set(specs) == set(TOOLS)
    params = specs["create_case"]["parameters"]
    assert "$ref" not in json.dumps(params) and "$defs" not in params
    assert params["properties"]["case_type"]["enum"] == [
        "KYC_UPDATE", "ACCESS_REQUEST", "INCIDENT", "DATA_FIX", "REPORT_REQUEST"]
    assert {"story_id", "case_type", "requested_by", "confidence"} <= set(params["required"])
