"""The same tools exposed over the Model Context Protocol (MCP).

MCP is an open standard for connecting AI applications to tools and data. Exposing the
tools here means any MCP client (Claude Desktop, Claude Code, an IDE assistant, another
agent) can read stories and create cases through exactly the same guardrails as this
project's own agent: schema validation, confidence threshold, requester checks, one case
per story. The rules live in the tools, so they hold whoever the caller is.

Run:   python -m story2case mcp            (stdio transport, for desktop clients)
"""
from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from story2case import tools as T
from story2case.models import CaseDraft
from story2case.runtime import build_context


def build_server(ctx: T.ToolContext | None = None) -> MCPServer:
    ctx = ctx or build_context()
    server = MCPServer("story2case", instructions="Turn Azure DevOps stories into validated bank cases. "
                       "Read the story, check for an existing case, confirm the requester, then create the "
                       "case or request human review.")

    @server.tool(description=T.TOOLS["get_story"].description)
    def get_story(story_id: int) -> dict:
        return T.get_story(ctx, T.StoryIdArgs(story_id=story_id))

    @server.tool(description=T.TOOLS["lookup_employee"].description)
    def lookup_employee(employee_id: str) -> dict:
        return T.lookup_employee(ctx, T.EmployeeArgs(employee_id=employee_id))

    @server.tool(description=T.TOOLS["find_existing_case"].description)
    def find_existing_case(story_id: int) -> dict:
        return T.find_existing_case(ctx, T.StoryIdArgs(story_id=story_id))

    @server.tool(description=T.TOOLS["create_case"].description)
    def create_case(draft: CaseDraft) -> dict:
        return T.create_case(ctx, draft)

    @server.tool(description=T.TOOLS["request_human_review"].description)
    def request_human_review(story_id: int, reason: str, draft: dict | None = None) -> dict:
        return T.execute(ctx, "request_human_review", {"story_id": story_id, "reason": reason, "draft": draft})

    return server


def main() -> None:
    build_server().run("stdio")


if __name__ == "__main__":
    main()
