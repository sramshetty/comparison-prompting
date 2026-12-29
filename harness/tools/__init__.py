"""The tools, the same for every model."""
from __future__ import annotations

from harness.tools import files, shell, submit
from harness.tools.base import Tool, ToolContext, ToolOutcome


def default_tools() -> list[Tool]:
    return [*files.TOOLS, *shell.TOOLS, *submit.TOOLS]


__all__ = ["Tool", "ToolContext", "ToolOutcome", "default_tools"]
