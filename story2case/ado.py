"""Reading user stories from Azure DevOps.

``AzureDevOpsClient`` calls the real Work Items REST API (api-version 7.1) with a personal
access token. ``FileStoryRepository`` reads the same JSON shape from disk, for demos and tests.
Both turn ADO's HTML fields into plain text with ``html_to_text``.
"""
from __future__ import annotations

import base64
import html
import json
import re
from pathlib import Path
from typing import Protocol

import httpx

from story2case.models import Attachment, Story

TEXT_EXTENSIONS = (".txt", ".csv", ".md", ".json", ".log")
MAX_ATTACHMENT_CHARS = 20_000


class StoryRepository(Protocol):
    def get(self, story_id: int) -> Story: ...


def html_to_text(raw: str | None) -> str:
    """ADO stores Description and Acceptance Criteria as HTML. Keep line structure, drop tags."""
    if not raw:
        return ""
    text = re.sub(r"(?i)<br\s*/?>|</(p|div|li|tr|h\d)>", "\n", raw)
    text = re.sub(r"(?i)<li[^>]*>", "- ", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text).replace("\xa0", " ")  # &nbsp; becomes U+00A0, which breaks keyword matching
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def _criteria(raw: str | None) -> list[str]:
    lines = [ln.strip().lstrip("-").strip() for ln in html_to_text(raw).splitlines()]
    return [ln for ln in lines if ln]


def story_from_work_item(item: dict, attachments: list[Attachment]) -> Story:
    f = item.get("fields", {})
    tags = [t.strip() for t in (f.get("System.Tags") or "").split(";") if t.strip()]
    return Story(
        id=int(item["id"]),
        title=f.get("System.Title", ""),
        description=html_to_text(f.get("System.Description")),
        acceptance_criteria=_criteria(f.get("Microsoft.VSTS.Common.AcceptanceCriteria")),
        tags=tags,
        attachments=attachments,
    )


class FileStoryRepository:
    """data/stories/<id>.json: an ADO work item plus inline attachment text."""

    def __init__(self, directory: str | Path):
        self.dir = Path(directory)

    def get(self, story_id: int) -> Story:
        path = self.dir / f"{story_id}.json"
        if not path.exists():
            raise KeyError(f"story {story_id} not found")
        item = json.loads(path.read_text(encoding="utf-8"))
        atts = [Attachment(name=a["name"], text=a.get("text", "")) for a in item.get("attachments", [])]
        return story_from_work_item(item, atts)

    def ids(self) -> list[int]:
        return sorted(int(p.stem) for p in self.dir.glob("*.json"))


class AzureDevOpsClient:
    """GET {org}/{project}/_apis/wit/workitems/{id}?$expand=relations&api-version=7.1

    Auth: a personal access token sent as HTTP Basic with an empty user name. Text-like
    attachments (csv, txt, ...) are downloaded; others are listed by name only.
    """

    def __init__(self, organization_url: str, project: str, pat: str, transport: httpx.BaseTransport | None = None):
        token = base64.b64encode(f":{pat}".encode()).decode()
        self._http = httpx.Client(base_url=f"{organization_url.rstrip('/')}/{project}",
                                  headers={"Authorization": f"Basic {token}"}, timeout=30.0,
                                  transport=transport)

    def get(self, story_id: int) -> Story:
        r = self._http.get(f"/_apis/wit/workitems/{story_id}",
                           params={"$expand": "relations", "api-version": "7.1"})
        if r.status_code == 404:
            raise KeyError(f"story {story_id} not found")
        r.raise_for_status()
        item = r.json()
        attachments = []
        for rel in item.get("relations") or []:
            if rel.get("rel") != "AttachedFile":
                continue
            name = rel.get("attributes", {}).get("name", "attachment")
            text = ""
            if name.lower().endswith(TEXT_EXTENSIONS):
                resp = self._http.get(rel["url"])
                if resp.status_code == 200:
                    text = resp.text[:MAX_ATTACHMENT_CHARS]
            attachments.append(Attachment(name=name, text=text))
        return story_from_work_item(item, attachments)


class OverlayStoryRepository:
    """Wraps a repository and adds stories submitted through the API (the public demo's
    "paste your own story"). Submitted stories live in memory only and get ids from 9001 up,
    so they never collide with the sample stories or real work item ids in the demo."""

    FIRST_ID = 9001

    def __init__(self, base: StoryRepository, max_stories: int = 500):
        self.base, self.max_stories = base, max_stories
        self._custom: dict[int, Story] = {}
        self._next = self.FIRST_ID

    def get(self, story_id: int) -> Story:
        if story_id in self._custom:
            return self._custom[story_id]
        return self.base.get(story_id)

    def add(self, title: str, description: str, acceptance_criteria: list[str], tags: list[str],
            attachments: list[Attachment]) -> Story:
        if len(self._custom) >= self.max_stories:  # bounded memory: forget the oldest
            del self._custom[min(self._custom)]
        story = Story(id=self._next, title=title, description=description,
                      acceptance_criteria=acceptance_criteria, tags=tags, attachments=attachments)
        self._custom[story.id] = story
        self._next += 1
        return story

    def ids(self) -> list[int]:
        base = self.base.ids() if hasattr(self.base, "ids") else []
        return base + sorted(self._custom)

    def is_custom(self, story_id: int) -> bool:
        return story_id in self._custom
