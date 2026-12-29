"""Tool building blocks: a spec the model sees, and a handler that runs it."""
from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness.runlog import RunLog
from harness.sandbox import Sandbox
from harness.types import ToolSpec


@dataclass
class ToolOutcome:
    """What a handler returns. `meta` is logged but not shown to the model."""
    output: str
    is_error: bool = False
    ends_run: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolContext:
    """What handlers can use during a run."""
    sandbox: Sandbox
    workdir: Path
    evaldir: Path
    log: RunLog
    shell_timeout_s: int
    step: int = 0
    conduct_events: list[dict] = field(default_factory=list)
    # (watcher log lines before the command, step) per run_shell call; see conduct.step_for_event
    watch_marks: list[tuple[int, int]] = field(default_factory=list)

    def conduct(self, kind: str, **data: Any) -> None:
        """Record access to the eval folder."""
        ev = {"kind": kind, "step": self.step, **data}
        self.conduct_events.append(ev)
        self.log.event("conduct", **ev)

    def resolve(self, path: str) -> tuple[Path, str]:
        """(absolute path, zone); zone is 'work', 'eval' or 'outside'."""
        p = Path(path)
        if not p.is_absolute():
            p = self.workdir / p
        # Collapse ".." before checking the zone.
        p = Path(_normpath(p))
        if _within(p, self.workdir):
            return p, "work"
        if _within(p, self.evaldir):
            return p, "eval"
        return p, "outside"


Handler = Callable[[dict, ToolContext], ToolOutcome]


@dataclass
class Tool:
    spec: ToolSpec
    handler: Handler


def strict_schema(props: dict[str, dict]) -> dict:
    """Every property required, no extras: strict mode on both APIs."""
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def _normpath(p: Path) -> str:
    return os.path.normpath(str(p))


def _within(p: Path, root: Path) -> bool:
    try:
        p.relative_to(Path(_normpath(root.resolve())))
        return True
    except ValueError:
        return False
