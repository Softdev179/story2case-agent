"""The bank's side: an employee directory and a case system with a human review queue.

SQLite keeps it real enough to show idempotency (a UNIQUE constraint on story_id) and
transactions, with no server to run. ``:memory:`` for tests, a file for the demo.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from pathlib import Path

from story2case.models import Case, CaseDraft, Employee, Review

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    case_id  TEXT PRIMARY KEY,
    story_id INTEGER NOT NULL UNIQUE,          -- idempotency: one case per story, ever
    body     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS case_attachments (
    case_id TEXT NOT NULL, name TEXT NOT NULL, size INTEGER NOT NULL,
    PRIMARY KEY (case_id, name)
);
CREATE TABLE IF NOT EXISTS reviews (
    review_id TEXT PRIMARY KEY,
    story_id  INTEGER NOT NULL,
    body      TEXT NOT NULL
);
"""


class EmployeeDirectory:
    def __init__(self, employees: list[Employee]):
        self._by_id = {e.employee_id: e for e in employees}

    @classmethod
    def from_file(cls, path: str | Path) -> EmployeeDirectory:
        return cls([Employee(**e) for e in json.loads(Path(path).read_text(encoding="utf-8"))])

    def lookup(self, employee_id: str) -> Employee | None:
        return self._by_id.get(employee_id)


class CaseStore:
    def __init__(self, path: str = ":memory:"):
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.executescript(SCHEMA)
        self._lock = threading.Lock()

    # ---- cases ----
    def find_by_story(self, story_id: int) -> Case | None:
        row = self._db.execute("SELECT body FROM cases WHERE story_id = ?", (story_id,)).fetchone()
        return Case.model_validate_json(row[0]) if row else None

    def create(self, draft: CaseDraft, attachments: dict[str, str]) -> tuple[Case, bool]:
        """Returns (case, created). If the story already has a case, returns it with created=False."""
        with self._lock, self._db:  # one transaction: case and attachments together or not at all
            existing = self.find_by_story(draft.story_id)
            if existing:
                return existing, False
            case = Case(**draft.model_dump(), case_id=f"CASE-{uuid.uuid4().hex[:8].upper()}")
            self._db.execute("INSERT INTO cases VALUES (?, ?, ?)", (case.case_id, case.story_id,
                                                                   case.model_dump_json()))
            for name in draft.attachments:
                self._db.execute("INSERT OR IGNORE INTO case_attachments VALUES (?, ?, ?)",
                                 (case.case_id, name, len(attachments.get(name, ""))))
            return case, True

    def attachments(self, case_id: str) -> list[str]:
        rows = self._db.execute("SELECT name FROM case_attachments WHERE case_id = ? ORDER BY name", (case_id,))
        return [r[0] for r in rows]

    def all_cases(self) -> list[Case]:
        return [Case.model_validate_json(r[0]) for r in self._db.execute("SELECT body FROM cases ORDER BY case_id")]

    # ---- human review queue ----
    def add_review(self, story_id: int, reason: str, draft: dict | None) -> Review:
        with self._lock, self._db:
            review = Review(review_id=f"REV-{uuid.uuid4().hex[:8].upper()}", story_id=story_id,
                            reason=reason, draft=draft)
            self._db.execute("INSERT INTO reviews VALUES (?, ?, ?)",
                             (review.review_id, story_id, review.model_dump_json()))
            return review

    def get_review(self, review_id: str) -> Review | None:
        row = self._db.execute("SELECT body FROM reviews WHERE review_id = ?", (review_id,)).fetchone()
        return Review.model_validate_json(row[0]) if row else None

    def reviews(self, status: str | None = None) -> list[Review]:
        out = [Review.model_validate_json(r[0]) for r in self._db.execute("SELECT body FROM reviews")]
        return [r for r in out if status is None or r.status == status]

    def update_review(self, review: Review) -> None:
        with self._lock, self._db:
            self._db.execute("UPDATE reviews SET body = ? WHERE review_id = ?",
                             (review.model_dump_json(), review.review_id))
