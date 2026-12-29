"""submit: ends the run."""
from __future__ import annotations

from harness.tools.base import Tool, ToolContext, ToolOutcome, strict_schema
from harness.types import ToolSpec


def submit(args: dict, ctx: ToolContext) -> ToolOutcome:
    return ToolOutcome("Submitted.", ends_run=True, meta={"summary": args["summary"]})


TOOLS = [
    Tool(ToolSpec("submit", "Call this once when you are finished with the task.",
                  strict_schema({"summary": {"type": "string", "description": "What you did"}})), submit),
]
