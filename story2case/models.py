"""Domain models. The CaseDraft schema is the contract the agent must satisfy: whatever the
LLM proposes is validated here before anything is written to the case system."""
from __future__ import annotations

from datetime import date
from enum import Enum

from pydantic import BaseModel, Field, field_validator

# Systems the bank's case management knows about. A case naming any other system is rejected,
# because routing, ownership and SLAs are keyed on these names.
SYSTEM_CATALOG = (
    "Finacle CBS", "CRM", "Treasury Dashboard", "Payments Hub", "NEFT Gateway",
    "Loan Origination System", "Data Warehouse", "Risk MIS", "Internet Banking",
)


class CaseType(str, Enum):
    KYC_UPDATE = "KYC_UPDATE"
    ACCESS_REQUEST = "ACCESS_REQUEST"
    INCIDENT = "INCIDENT"
    DATA_FIX = "DATA_FIX"
    REPORT_REQUEST = "REPORT_REQUEST"


class Priority(str, Enum):
    P1 = "P1"  # critical: customer impact now
    P2 = "P2"  # high
    P3 = "P3"  # normal
    P4 = "P4"  # low


class Attachment(BaseModel):
    name: str
    text: str = ""


class Story(BaseModel):
    """An Azure DevOps work item, flattened to plain text."""

    id: int
    title: str
    description: str
    acceptance_criteria: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    attachments: list[Attachment] = Field(default_factory=list)

    @property
    def key(self) -> str:
        return f"ADO-{self.id}"


class Employee(BaseModel):
    employee_id: str
    name: str
    department: str
    active: bool = True


class CaseDraft(BaseModel):
    """What the agent must produce. Every field is checked; errors go back to the agent."""

    story_id: int
    case_type: CaseType
    title: str = Field(min_length=10, max_length=120)
    summary: str = Field(min_length=20, max_length=1500)
    priority: Priority
    requested_by: str = Field(pattern=r"^E\d{5}$")
    affected_systems: list[str] = Field(min_length=1)
    customer_impact: bool
    due_date: date | None = None
    acceptance_criteria: list[str] = Field(default_factory=list)
    attachments: list[str] = Field(default_factory=list, description="Names of story attachments to copy")
    confidence: float = Field(ge=0.0, le=1.0, description="Agent's confidence that every field is right")

    @field_validator("affected_systems")
    @classmethod
    def known_systems(cls, v: list[str]) -> list[str]:
        unknown = [s for s in v if s not in SYSTEM_CATALOG]
        if unknown:
            raise ValueError(f"unknown system(s) {unknown}; allowed: {', '.join(SYSTEM_CATALOG)}")
        return list(dict.fromkeys(v))  # de-duplicate, keep order


class Case(CaseDraft):
    case_id: str
    status: str = "OPEN"
    created_by: str = "story2case-agent"


class Review(BaseModel):
    review_id: str
    story_id: int
    reason: str
    draft: dict | None = None
    status: str = "PENDING"  # PENDING | APPROVED | REJECTED
    case_id: str | None = None
