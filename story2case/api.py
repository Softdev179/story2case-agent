"""HTTP API: run the agent on a story, and the human review queue.

    POST /runs/{story_id}                  run the agent; returns outcome and full trace
    GET  /reviews?status=PENDING           stories waiting for a human
    POST /reviews/{id}/approve             reviewer submits corrected fields -> case created
    POST /reviews/{id}/reject              reviewer closes it with a note
    GET  /cases                            cases created so far
    GET  /stories, /stories/{id}           sample stories (and ones submitted below)
    POST /stories                          submit your own story (demo; kept in memory)
    GET  /info, /health                    model in use, liveness

Run: uvicorn story2case.api:app --reload    (docs at /docs)
"""
from __future__ import annotations

import os
import threading

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ValidationError

from story2case.agent import Agent
from story2case.models import Attachment, CaseDraft
from story2case.ratelimit import RateLimiter, client_ip
from story2case.runtime import build_agent

app = FastAPI(title="story2case agent", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
agent: Agent = build_agent(os.getenv("CASE_DB"))
# The agent keeps per-run state (PII counts, fallback status), so runs are serialised.
# Fine for a demo instance; a scaled service would build an Agent per request.
_run_lock = threading.Lock()
limiter = RateLimiter(int(os.getenv("RATE_LIMIT_PER_MINUTE", "0")))
global_limiter = RateLimiter(int(os.getenv("RATE_LIMIT_GLOBAL_PER_MINUTE", "0")))


def rate_limited(request: Request) -> None:
    limiter.check(client_ip(request))
    global_limiter.check("*")


class NewAttachment(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    text: str = Field(default="", max_length=20_000)


class NewStory(BaseModel):
    title: str = Field(min_length=3, max_length=200)
    description: str = Field(min_length=10, max_length=8_000)
    acceptance_criteria: list[str] = Field(default_factory=list, max_length=20)
    tags: list[str] = Field(default_factory=list, max_length=10)
    attachments: list[NewAttachment] = Field(default_factory=list, max_length=5)


class Decision(BaseModel):
    reviewer: str
    note: str = ""


class Approval(Decision):
    draft: dict


@app.get("/")
def root() -> dict:
    """What a person sees when they open the service's bare URL."""
    demo = os.getenv("DEMO_URL", "https://ai-portfolio-spx6.onrender.com")
    return {"service": "story2case agent API",
            "what": "A tool-calling LLM agent that turns Azure DevOps stories into validated bank cases, "
                    "checks duplicates and requesters, and sends uncertain ones to human review.",
            "try_it": f"{demo}/#story", "api_docs": "/docs",
            "source": "https://github.com/Softdev179/story2case-agent"}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/info")
def info() -> dict:
    llm = agent.llm
    primary = getattr(llm, "primary", llm)
    return {"llm": getattr(primary, "model", "offline rule-based agent model"),
            "fallback_offline": hasattr(llm, "fallback"), "max_steps": agent.max_steps,
            "review_threshold": agent.ctx.review_threshold}


@app.get("/stories")
def stories() -> list[dict]:
    repo = agent.ctx.stories
    out = []
    for sid in repo.ids():
        st = repo.get(sid)
        out.append({"id": st.id, "title": st.title, "tags": st.tags,
                    "custom": getattr(repo, "is_custom", lambda _: False)(sid)})
    return out


@app.get("/stories/{story_id}")
def story(story_id: int) -> dict:
    try:
        return agent.ctx.stories.get(story_id).model_dump()
    except KeyError as e:
        raise HTTPException(404, f"story {story_id} not found") from e


@app.post("/stories", status_code=201, dependencies=[Depends(rate_limited)])
def submit_story(body: NewStory) -> dict:
    repo = agent.ctx.stories
    if not hasattr(repo, "add"):
        raise HTTPException(405, "stories come from Azure DevOps in this deployment")
    st = repo.add(body.title, body.description, body.acceptance_criteria, body.tags,
                  [Attachment(name=a.name, text=a.text) for a in body.attachments])
    return st.model_dump()


@app.post("/runs/{story_id}", dependencies=[Depends(rate_limited)])
def run(story_id: int) -> dict:
    with _run_lock:
        result = agent.run(story_id)
        fallback_error = getattr(agent.llm, "error", None)
    return {"story_id": story_id, "outcome": result.outcome, "case_id": result.case_id,
            "review_id": result.review_id, "final_message": result.final_message,
            "pii_masked": result.pii_masked, "answered_by": result.answered_by,
            "fallback_reason": fallback_error,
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
