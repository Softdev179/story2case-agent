"""The agent's tools: what the LLM may do, and the rules it can't talk its way around.

Each tool has a Pydantic argument model (which becomes the JSON schema the LLM sees) and a
function. Tool errors are RETURNED to the model as {"error": ...} rather than raised, so the
model can read what was wrong and correct itself, which is how agents recover from mistakes.

Guardrails live here, in code, not only in the prompt:
  * get_story masks PII before the model sees any story text
  * create_case validates the full CaseDraft schema, checks the requester exists and is
    active, checks attachment names, and REFUSES drafts below the confidence threshold
  * one case per story (database UNIQUE constraint), so a retried run can't duplicate work
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel, Field, ValidationError

from story2case.ado import StoryRepository
from story2case.cases import CaseStore, EmployeeDirectory
from story2case.models import CaseDraft
from story2case.pii import redact

ATTACHMENT_PREVIEW_CHARS = 600


@dataclass
class ToolContext:
    stories: StoryRepository
    employees: EmployeeDirectory
    cases: CaseStore
    review_threshold: float = 0.75
    pii_seen: dict[str, int] = field(default_factory=dict)  # what was masked during this run


# ---------------------------------------------------------------- argument models
class StoryIdArgs(BaseModel):
    story_id: int = Field(description="Azure DevOps work item id, e.g. 1041")


class EmployeeArgs(BaseModel):
    employee_id: str = Field(description="Employee id like E10234")


class ReviewArgs(BaseModel):
    story_id: int
    reason: str = Field(min_length=10, description="Why a human must decide: what is missing or uncertain")
    draft: dict | None = Field(default=None, description="Best-effort draft case fields, if any")


# ---------------------------------------------------------------- tool functions
def _mask(ctx: ToolContext, text: str) -> str:
    masked, counts = redact(text)
    for k, v in counts.items():
        ctx.pii_seen[k] = ctx.pii_seen.get(k, 0) + v
    return masked


def get_story(ctx: ToolContext, args: StoryIdArgs) -> dict:
    try:
        s = ctx.stories.get(args.story_id)
    except KeyError:
        return {"error": f"story {args.story_id} does not exist"}
    return {
        "story_id": s.id, "key": s.key, "title": _mask(ctx, s.title),
        "description": _mask(ctx, s.description),
        "acceptance_criteria": [_mask(ctx, c) for c in s.acceptance_criteria],
        "tags": s.tags,
        "attachments": [{"name": a.name, "chars": len(a.text),
                         "preview": _mask(ctx, a.text[:ATTACHMENT_PREVIEW_CHARS])} for a in s.attachments],
    }


def lookup_employee(ctx: ToolContext, args: EmployeeArgs) -> dict:
    e = ctx.employees.lookup(args.employee_id.strip().upper())
    if e is None:
        return {"error": f"no employee with id {args.employee_id}"}
    return e.model_dump()


def find_existing_case(ctx: ToolContext, args: StoryIdArgs) -> dict:
    c = ctx.cases.find_by_story(args.story_id)
    return {"exists": True, "case_id": c.case_id, "status": c.status} if c else {"exists": False}


def create_case(ctx: ToolContext, args: CaseDraft) -> dict:
    if args.confidence < ctx.review_threshold:
        return {"error": f"confidence {args.confidence:.2f} is below {ctx.review_threshold:.2f}: "
                         "call request_human_review instead of creating the case"}
    try:
        story = ctx.stories.get(args.story_id)
    except KeyError:
        return {"error": f"story {args.story_id} does not exist"}
    emp = ctx.employees.lookup(args.requested_by)
    if emp is None or not emp.active:
        return {"error": f"requested_by {args.requested_by} is not an active employee; "
                         "check the story or request human review"}
    known = {a.name: a.text for a in story.attachments}
    missing = [n for n in args.attachments if n not in known]
    if missing:
        return {"error": f"attachments {missing} are not on the story; available: {sorted(known)}"}
    case, created = ctx.cases.create(args, known)
    return {"case_id": case.case_id, "created": created,
            "note": "case created" if created else "a case already existed for this story; nothing changed",
            "attachments_copied": ctx.cases.attachments(case.case_id)}


def request_human_review(ctx: ToolContext, args: ReviewArgs) -> dict:
    review = ctx.cases.add_review(args.story_id, args.reason, args.draft)
    return {"review_id": review.review_id, "status": review.status}


# ---------------------------------------------------------------- registry
@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args: type[BaseModel]
    fn: Callable[[ToolContext, Any], dict]
    terminal: bool = False  # a successful call ends the run


TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("get_story", "Read an Azure DevOps story (PII already masked) with attachment previews.",
         StoryIdArgs, get_story),
    Tool("lookup_employee", "Look up an employee by id to confirm the requester exists and see their department.",
         EmployeeArgs, lookup_employee),
    Tool("find_existing_case", "Check whether a case already exists for this story. Call before create_case.",
         StoryIdArgs, find_existing_case),
    Tool("create_case", "Create the case. Fails with an explanation if any field is invalid or confidence "
         "is below the threshold.", CaseDraft, create_case, terminal=True),
    Tool("request_human_review", "Send the story to a human reviewer when information is missing, "
         "ambiguous or invalid.", ReviewArgs, request_human_review, terminal=True),
]}


def _inline_refs(schema: dict) -> dict:
    """Pydantic puts enums in $defs and points to them with $ref. Some models (and Ollama) handle
    flat schemas better, so references are inlined."""
    defs = schema.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(dict(defs[node["$ref"].split("/")[-1]]))
            return {k: walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


def openai_tool_specs() -> list[dict]:
    """Tool definitions in the OpenAI function-calling format."""
    return [{"type": "function", "function": {
        "name": t.name, "description": t.description,
        "parameters": _inline_refs(t.args.model_json_schema())}} for t in TOOLS.values()]


def execute(ctx: ToolContext, name: str, raw_args: str | dict) -> dict:
    """Run a tool call from the model. Never raises: every problem becomes an error result."""
    tool = TOOLS.get(name)
    if tool is None:
        return {"error": f"unknown tool '{name}'; available: {', '.join(TOOLS)}"}
    try:
        data = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
    except json.JSONDecodeError as e:
        return {"error": f"arguments are not valid JSON: {e.msg}"}
    try:
        args = tool.args.model_validate(data)
    except ValidationError as e:
        problems = [f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors()]
        return {"error": "invalid arguments", "details": problems}
    return tool.fn(ctx, args)
