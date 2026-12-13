"""Rule-based field extraction, used by the offline stand-in for the LLM.

It exists so the whole agent loop (tool calls, validation, review routing, tracing) can run
in tests and CI with no API key, and as a baseline that a real model must beat in the
evaluation. It is deliberately simple: keyword rules and regexes over the masked story text.
"""
from __future__ import annotations

import re

from story2case.models import SYSTEM_CATALOG

# Order matters: the first matching rule wins (an outage that mentions "access" is an incident).
TYPE_RULES = [
    ("INCIDENT", r"\b(fail(ed|ing|ure)?|outage|down|stuck|error|locked out|not working|breach)\b"),
    ("KYC_UPDATE", r"\b(kyc|re-kyc|address update|update (the )?registered address|customer details)\b"),
    ("ACCESS_REQUEST", r"\b(access|permission|role|entitlement|onboard user)\b"),
    ("DATA_FIX", r"\b(data fix|correct(ion)?|wrong|incorrect|mismatch|fix the (data|records))\b"),
    ("REPORT_REQUEST", r"\b(report|mis|dashboard extract|regulatory return)\b"),
]
PRIORITY_RULES = [("P1", r"\b(critical|sev ?1|p1)\b"), ("P2", r"\b(high|urgent|p2)\b"),
                  ("P3", r"\b(medium|normal|p3)\b"), ("P4", r"\b(low|p4)\b")]
REQUESTER = re.compile(r"\b(E\d{5})\b")
DUE = re.compile(r"\bdue(?: date)?\s*[:\-]?\s*(\d{4}-\d{2}-\d{2})", re.I)
MENTIONED_SYSTEM = re.compile(r"systems?\s*:\s*([^\n.]+)", re.I)
CUSTOMER_IMPACT = re.compile(r"\b(customers? (are|were|is) (affected|impacted)|customer impact: yes|"
                             r"payments? (are |were )?stuck)\b", re.I)


def extract(story: dict) -> tuple[dict, float, list[str]]:
    """Returns (draft fields, confidence 0-1, notes on what was uncertain)."""
    text = "\n".join([story["title"], story["description"], *story.get("acceptance_criteria", [])])
    low = text.lower()
    notes: list[str] = []
    confidence = 1.0

    case_type = next((t for t, rx in TYPE_RULES if re.search(rx, low)), None)
    if case_type is None:
        case_type, confidence = "DATA_FIX", confidence - 0.35
        notes.append("could not tell the case type from the text")

    priority = next((p for p, rx in PRIORITY_RULES if re.search(rx, low)), None)
    if priority is None:
        priority, confidence = "P3", confidence - 0.1
        notes.append("no priority stated; assumed P3")

    m = REQUESTER.search(text)
    requested_by = m.group(1) if m else None
    if requested_by is None:
        confidence -= 0.45
        notes.append("no requester employee id in the story")

    systems: list[str] = []
    named = MENTIONED_SYSTEM.search(text)
    if named:
        # Take what the story says literally, so an unknown system fails validation and goes to review.
        systems = [s.strip() for s in re.split(r",|;| and ", named.group(1)) if s.strip()]
    else:
        systems = [s for s in SYSTEM_CATALOG if s.lower() in low]
    if not systems:
        confidence -= 0.25
        notes.append("no affected system identified")

    due = DUE.search(text)
    draft = {
        "story_id": story["story_id"],
        "case_type": case_type,
        "title": story["title"][:120],
        "summary": story["description"][:600] if len(story["description"]) >= 20
        else (story["description"] + " (summary too short in story)").ljust(20, "."),
        "priority": priority,
        "requested_by": requested_by,
        "affected_systems": systems,
        "customer_impact": bool(CUSTOMER_IMPACT.search(text)) or priority == "P1",
        "due_date": due.group(1) if due else None,
        "acceptance_criteria": story.get("acceptance_criteria", []),
        "attachments": [a["name"] for a in story.get("attachments", [])],
        "confidence": round(max(0.0, confidence), 2),
    }
    return draft, draft["confidence"], notes
