"""HTTP API: run the agent on a story, and the human review queue.

    POST /runs/{story_id}                  run the agent; returns outcome and full trace
    GET  /reviews?status=PENDING           stories waiting for a human
    POST /reviews/{id}/approve             reviewer submits corrected fields -> case created
    POST /reviews/{id}/reject              reviewer closes it with a note
    GET  /cases                            cases created so far

Run: uvicorn story2case.api:app --reload    (docs at /docs)
"""
from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ValidationError

from story2case.agent import Agent
from story2case.models import CaseDraft
from story2case.runtime import build_agent

app = FastAPI(title="story2case agent", version="0.1.0")
agent: Agent = build_agent(os.getenv("CASE_DB"))


class Decision(BaseModel):
    reviewer: str
    note: str = ""


class Approval(Decision):
    draft: dict


@app.post("/runs/{story_id}")
def run(story_id: int) -> dict:
    result = agent.run(story_id)
    return {"outcome": result.outcome, "case_id": result.case_id, "review_id": result.review_id,
            "final_message": result.final_message, "pii_masked": result.pii_masked,
            "steps": [s.__dict__ for s in result.steps], "usage": result.usage}


@app.get("/reviews")
def reviews(status: str | None = "PENDING") -> list[dict]:
    return [r.model_dump() for r in agent.ctx.cases.reviews(status)]


@app.post("/reviews/{review_id}/approve")
def approve(review_id: str, body: Approval) -> dict:
    review = agent.ctx.cases.get_review(review_id)
    if review is None:
        raise HTTPException(404, "no such review")
    if review.status != "PENDING":
        raise HTTPException(409, f"review is already {review.status}")
    # A human-approved draft still goes through the same validation as the agent's.
    try:
        draft = CaseDraft.model_validate({**body.draft, "story_id": review.story_id, "confidence": 1.0})
    except ValidationError as e:
        raise HTTPException(422, [f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()]) from e
    if agent.ctx.employees.lookup(draft.requested_by) is None:
        raise HTTPException(422, f"requested_by {draft.requested_by} is not a known employee")
    story = agent.ctx.stories.get(review.story_id)
    case, _ = agent.ctx.cases.create(draft, {a.name: a.text for a in story.attachments})
    review.status, review.case_id = "APPROVED", case.case_id
    review.reason += f" | approved by {body.reviewer}: {body.note}".rstrip(": ")
    agent.ctx.cases.update_review(review)
    return {"review_id": review_id, "status": review.status, "case_id": case.case_id}


@app.post("/reviews/{review_id}/reject")
def reject(review_id: str, body: Decision) -> dict:
    review = agent.ctx.cases.get_review(review_id)
    if review is None:
        raise HTTPException(404, "no such review")
    if review.status != "PENDING":
        raise HTTPException(409, f"review is already {review.status}")
    review.status = "REJECTED"
    review.reason += f" | rejected by {body.reviewer}: {body.note}"
    agent.ctx.cases.update_review(review)
    return {"review_id": review_id, "status": review.status}


@app.get("/cases")
def cases() -> list[dict]:
    return [c.model_dump(mode="json") for c in agent.ctx.cases.all_cases()]
