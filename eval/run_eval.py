"""Evaluate the agent on the labelled sample stories.

Metrics
  outcome accuracy    CREATED / REVIEW / DUPLICATE as expected
  field accuracy      on stories that should be created and were: each field compared exactly
  unsafe creates      a case created where a human should have decided: the worst error
  missed automation   sent to review although it could have been created (costs reviewer time)
  avg steps, tokens   cost of the run

    python -m eval.run_eval                         offline stand-in
    STORY2CASE_LLM=openai LLM_MODEL=gpt-4o-mini python -m eval.run_eval --out eval/results_gpt4omini.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from story2case.runtime import build_agent

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ["case_type", "priority", "requested_by", "affected_systems", "due_date", "customer_impact"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    expected = json.loads((ROOT / "eval" / "expected.json").read_text())
    agent = build_agent()
    rows, field_hits, field_total = [], 0, 0
    unsafe = missed = correct = steps = tokens = 0
    for sid, exp in expected.items():
        res = agent.run(int(sid))
        steps += len(res.steps)
        tokens += res.usage.get("prompt_tokens", 0) + res.usage.get("completion_tokens", 0)
        ok = res.outcome == exp["outcome"]
        correct += ok
        if res.outcome == "CREATED" and exp["outcome"] == "REVIEW":
            unsafe += 1
        if res.outcome == "REVIEW" and exp["outcome"] == "CREATED":
            missed += 1
        wrong = []
        if ok and res.outcome == "CREATED":
            case = agent.ctx.cases.find_by_story(int(sid)).model_dump(mode="json")
            for f in FIELDS:
                got = case[f]
                want = exp[f]
                hit = sorted(got) == sorted(want) if isinstance(want, list) else got == want
                field_hits += hit
                field_total += 1
                if not hit:
                    wrong.append(f"{f}: {got!r} (expected {want!r})")
        rows.append((sid, exp["outcome"], res.outcome, "; ".join(wrong) or ("ok" if ok else "wrong outcome")))

    n = len(expected)
    llm = os.getenv("STORY2CASE_LLM", "offline")
    model = os.getenv("LLM_MODEL", "rule-based stand-in") if llm == "openai" else "rule-based stand-in"
    lines = [f"# story2case evaluation ({model})", "",
             "| Metric | Value |", "|---|---|",
             f"| Outcome accuracy | {correct}/{n} ({correct / n:.0%}) |",
             f"| Field accuracy (created cases) | {field_hits}/{field_total} "
             f"({(field_hits / field_total if field_total else 0):.0%}) |",
             f"| Unsafe creates (should have been reviewed) | {unsafe} |",
             f"| Missed automation (reviewed but creatable) | {missed} |",
             f"| Average steps per story | {steps / n:.1f} |",
             f"| Tokens used | {tokens} |", "",
             "| Story | Expected | Got | Notes |", "|---|---|---|---|"]
    lines += [f"| ADO-{s} | {e} | {g} | {note} |" for s, e, g, note in rows]
    report = "\n".join(lines) + "\n"
    if a.out:
        Path(a.out).write_text(report)
    sys.stdout.write(report)


if __name__ == "__main__":
    main()
