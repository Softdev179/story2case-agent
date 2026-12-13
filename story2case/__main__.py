"""Command line.

    python -m story2case run 1041          run the agent on one story and print the trace
    python -m story2case run-all           run every sample story
    python -m story2case mcp               start the MCP server (stdio)
"""
from __future__ import annotations

import argparse

from story2case.runtime import build_agent


def main() -> None:
    p = argparse.ArgumentParser(prog="story2case")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("story_id", type=int)
    sub.add_parser("run-all")
    sub.add_parser("mcp")
    a = p.parse_args()

    if a.cmd == "mcp":
        from story2case.mcp_server import main as mcp_main

        mcp_main()
        return
    agent = build_agent()
    ids = [a.story_id] if a.cmd == "run" else agent.ctx.stories.ids()
    for sid in ids:
        res = agent.run(sid)
        print(f"\n=== ADO-{sid}: {res.outcome}  case={res.case_id} review={res.review_id} pii={res.pii_masked}")
        for s in res.steps:
            if s.tool:
                shown = {k: v for k, v in (s.arguments or {}).items() if k not in ("summary", "acceptance_criteria")}
                print(f"  {s.n}. {s.tool}({shown}) -> {str(s.result)[:160]}")
            else:
                print(f"  {s.n}. final: {s.message}")


if __name__ == "__main__":
    main()
