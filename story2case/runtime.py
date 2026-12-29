"""Builds the shared objects (stories, employees, case store, LLM) from environment variables.

STORY2CASE_LLM      offline (default) | openai
LLM_BASE_URL        e.g. https://api.openai.com/v1 or http://localhost:11434/v1 (Ollama)
LLM_API_KEY, LLM_MODEL
ADO_ORG_URL, ADO_PROJECT, ADO_PAT   read stories from Azure DevOps instead of data/stories
LLM_TIMEOUT_S, LLM_MAX_RETRIES
LLM_FALLBACK_OFFLINE  true (default): if the real model fails, finish the run offline
STORY2CASE_DATA     folder with stories/ and employees.json (default: repo's data/)
CASE_DB             SQLite file for cases and reviews (default: in memory)
"""
from __future__ import annotations

import os
from pathlib import Path

from story2case.ado import AzureDevOpsClient, FileStoryRepository, OverlayStoryRepository
from story2case.agent import Agent
from story2case.cases import CaseStore, EmployeeDirectory
from story2case.llm import FallbackLLM, OfflineAgentLLM, OpenAICompatibleLLM
from story2case.models import CaseDraft
from story2case.tools import ToolContext

# Repo checkout by default; STORY2CASE_DATA when the package is installed elsewhere (Docker).
DATA = Path(os.getenv("STORY2CASE_DATA", Path(__file__).resolve().parent.parent / "data"))


def build_context(db: str | None = None) -> ToolContext:
    if os.getenv("ADO_ORG_URL"):
        stories = AzureDevOpsClient(os.environ["ADO_ORG_URL"], os.environ["ADO_PROJECT"], os.environ["ADO_PAT"])
    else:
        stories = FileStoryRepository(DATA / "stories")
    stories = OverlayStoryRepository(stories)
    store = CaseStore(db or os.getenv("CASE_DB", ":memory:"))
    seed_demo_case(store)
    return ToolContext(stories, EmployeeDirectory.from_file(DATA / "employees.json"), store,
                       float(os.getenv("REVIEW_THRESHOLD", "0.75")))


def seed_demo_case(store: CaseStore) -> None:
    """Story 1048 already has a case (raised by the service desk), to demonstrate duplicate detection."""
    store.create(CaseDraft(story_id=1048, case_type="ACCESS_REQUEST",
                           title="Access to Internet Banking admin console",
                           summary="Raised manually by the service desk before the story was automated.",
                           priority="P3", requested_by="E10234", affected_systems=["Internet Banking"],
                           customer_impact=False, confidence=1.0), {})


def build_llm():
    if os.getenv("STORY2CASE_LLM", "offline") == "openai":
        llm = OpenAICompatibleLLM(os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
                                  os.getenv("LLM_API_KEY", ""), os.getenv("LLM_MODEL", "gpt-4o-mini"),
                                  timeout_s=float(os.getenv("LLM_TIMEOUT_S", "60")),
                                  max_retries=max(1, int(os.getenv("LLM_MAX_RETRIES", "3"))))
        if os.getenv("LLM_FALLBACK_OFFLINE", "true").lower() == "true":
            return FallbackLLM(llm, OfflineAgentLLM())
        return llm
    return OfflineAgentLLM()


def build_agent(db: str | None = None) -> Agent:
    return Agent(build_llm(), build_context(db))
