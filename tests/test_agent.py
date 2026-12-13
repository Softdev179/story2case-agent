import json

import pytest
from conftest import good_draft

from story2case.agent import Agent
from story2case.llm import AssistantTurn, OfflineAgentLLM, ToolCall


@pytest.mark.parametrize("story_id,outcome", [
    (1041, "CREATED"), (1043, "CREATED"), (1046, "REVIEW"), (1047, "REVIEW"),
    (1048, "DUPLICATE"), (1051, "REVIEW"), (1052, "REVIEW"),
])
def test_offline_agent_outcomes(ctx, story_id, outcome):
    assert Agent(OfflineAgentLLM(), ctx).run(story_id).outcome == outcome


def test_created_case_fields_and_trace(ctx):
    r = Agent(OfflineAgentLLM(), ctx).run(1043)
    case = ctx.cases.find_by_story(1043)
    assert (case.case_type.value, case.priority.value, case.customer_impact) == ("INCIDENT", "P1", True)
    assert [s.tool for s in r.steps] == ["get_story", "find_existing_case", "lookup_employee", "create_case", None]


def test_invalid_draft_is_routed_to_review_with_the_reason(ctx):
    r = Agent(OfflineAgentLLM(), ctx).run(1051)
    review = ctx.cases.get_review(r.review_id)
    assert "SAP HR" in review.reason and review.draft["affected_systems"] == ["SAP HR"]
    assert ctx.cases.find_by_story(1051) is None


class Scripted:
    """A fake 'real' model: replays a fixed list of turns, like recorded LLM output."""

    def __init__(self, turns):
        self.turns, self.seen = list(turns), []

    def next(self, messages, tools):
        self.seen.append(list(messages))  # copy: the agent keeps appending to the same list
        return self.turns.pop(0) if self.turns else AssistantTurn("done")


def call(name, **args):
    return AssistantTurn(None, [ToolCall(f"c_{name}", name, json.dumps(args))])


def test_model_self_corrects_after_a_tool_error(ctx):
    llm = Scripted([
        call("create_case", **good_draft(affected_systems=["Treasury"])),   # wrong system name
        call("create_case", **good_draft()),                                  # fixed after reading the error
        AssistantTurn("Created."),
    ])
    r = Agent(llm, ctx).run(1042)
    assert r.outcome == "CREATED"
    error_seen = json.loads(llm.seen[1][-1]["content"])
    assert error_seen["error"] == "invalid arguments" and "Treasury" in " ".join(error_seen["details"])


def test_step_limit_fails_safe_to_review(ctx):
    looping = Scripted([call("get_story", story_id=1042)] * 20)
    r = Agent(looping, ctx, max_steps=4).run(1042)
    assert r.outcome == "REVIEW" and "step limit" in ctx.cases.get_review(r.review_id).reason
    assert ctx.cases.find_by_story(1042) is None


def test_model_that_just_chats_fails_safe_to_review(ctx):
    r = Agent(Scripted([AssistantTurn("I think this is an access request.")]), ctx).run(1042)
    assert r.outcome == "REVIEW" and "without creating a case" in ctx.cases.get_review(r.review_id).reason


def test_duplicate_is_decided_by_the_tool_result_not_the_wording(ctx):
    llm = Scripted([call("find_existing_case", story_id=1048), AssistantTurn("Nothing to do here.")])
    r = Agent(llm, ctx).run(1048)
    assert r.outcome == "DUPLICATE" and r.case_id == ctx.cases.find_by_story(1048).case_id
