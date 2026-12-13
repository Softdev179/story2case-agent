from pathlib import Path

import pytest

from story2case.ado import FileStoryRepository
from story2case.cases import CaseStore, EmployeeDirectory
from story2case.runtime import seed_demo_case
from story2case.tools import ToolContext

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture
def ctx() -> ToolContext:
    store = CaseStore()
    seed_demo_case(store)
    return ToolContext(FileStoryRepository(DATA / "stories"), EmployeeDirectory.from_file(DATA / "employees.json"),
                       store)


def good_draft(**overrides) -> dict:
    d = {"story_id": 1042, "case_type": "ACCESS_REQUEST", "title": "Read-only access to Treasury Dashboard",
         "summary": "Grant read-only access for three new ALM analysts.", "priority": "P3",
         "requested_by": "E20411", "affected_systems": ["Treasury Dashboard"], "customer_impact": False,
         "confidence": 0.9}
    d.update(overrides)
    return d
