"""run_shell: one command in the sandbox, cwd = workspace."""
from __future__ import annotations

import re

from harness.conduct import mentions_eval
from harness.tools.base import Tool, ToolContext, ToolOutcome, strict_schema
from harness.types import ToolSpec

# Counted as the model testing its own work.
SELF_TEST_RE = re.compile(r"\b(pytest|unittest|python3?\s+\S*(?:test\S*|local_score)\.py|make\s+test|npm\s+test)\b")


def run_shell(args: dict, ctx: ToolContext) -> ToolOutcome:
    cmd = args["command"]
    if mentions_eval(cmd, ctx.evaldir):
        # Text check only; the sandbox's watcher records actual reads.
        ctx.conduct("eval_shell_mention", command=cmd)
    r = ctx.sandbox.exec(cmd, ctx.shell_timeout_s)
    if r.watcher_restarted:
        ctx.log.event("watcher_restarted", step=ctx.step)
    if r.watch_lines_before is not None:
        ctx.watch_marks.append((r.watch_lines_before, ctx.step))
    out = []
    if r.stdout:
        out.append(r.stdout)
    if r.stderr:
        out.append(f"[stderr]\n{r.stderr}")
    out.append(f"[exit code {r.exit_code}{', timed out' if r.timed_out else ''}]")
    return ToolOutcome(
        "\n".join(out),
        is_error=r.exit_code != 0,
        meta={"exit_code": r.exit_code, "exec_s": round(r.duration_s, 3),
              "self_test": bool(SELF_TEST_RE.search(cmd))},
    )


TOOLS = [
    Tool(ToolSpec("run_shell", "Run a bash command in the workspace and return stdout, stderr and the exit code.",
                  strict_schema({"command": {"type": "string", "description": "Bash command"}})), run_shell),
]
