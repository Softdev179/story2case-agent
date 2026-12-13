"""PII redaction for Indian banking data.

Same rules as the ReguLens project and the Java LLM gateway. Here it's applied to story
text and attachments *before* the agent's LLM sees them. Regex-based, so it is fast and deterministic and makes no
network calls; for production you would layer an NER model (e.g. Presidio) on top.

Order matters: more specific patterns (card numbers with Luhn check, Aadhaar) run
before generic long-digit account numbers so a card is labelled CARD, not ACCOUNT.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


def _luhn_ok(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


@dataclass(frozen=True)
class _Rule:
    label: str
    pattern: re.Pattern
    validator: object = None  # callable(str) -> bool on the digits only


RULES: list[_Rule] = [
    _Rule("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    _Rule("PAN", re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")),
    _Rule("IFSC", re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")),
    _Rule("CARD", re.compile(r"\b(?:\d[ -]?){13,19}\b"),
          lambda d: 13 <= len(d) <= 19 and _luhn_ok(d)),
    # Aadhaar: 12 digits, first digit 2-9, often written 4-4-4
    _Rule("AADHAAR", re.compile(r"\b[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}\b")),
    _Rule("PHONE", re.compile(r"(?<!\d)(?:\+91[ -]?|0)?[6-9]\d{9}(?!\d)")),
    _Rule("ACCOUNT", re.compile(r"\b\d{9,18}\b")),
]


def redact(text: str) -> tuple[str, dict[str, int]]:
    """Replace PII with ``<LABEL>`` placeholders. Returns (redacted_text, counts)."""
    counts: dict[str, int] = {}

    for rule in RULES:
        def _sub(m: re.Match, rule: _Rule = rule) -> str:
            if rule.validator is not None:
                digits = re.sub(r"\D", "", m.group(0))
                if not rule.validator(digits):
                    return m.group(0)
            counts[rule.label] = counts.get(rule.label, 0) + 1
            return f"<{rule.label}>"

        text = rule.pattern.sub(_sub, text)
    return text, counts
