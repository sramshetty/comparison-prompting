"""Sandbox interface: where the model's shell commands run. The workspace has the same path
inside and outside, so the file tools can use the host copy."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ExecResult:
    stdout: str
    stderr: str
    exit_code: int
    duration_s: float
    timed_out: bool = False
    watcher_restarted: bool = False         # the eval watcher had died
    watch_lines_before: int | None = None   # watcher log length before the command


class Sandbox(ABC):
    def __init__(self, name: str, workdir: Path, evaldir: Path):
        self.name = name
        self.workdir = workdir
        self.evaldir = evaldir

    @abstractmethod
    def start(self) -> dict:
        """Create the sandbox. Returns details for meta.json."""

    @abstractmethod
    def exec(self, command: str, timeout_s: int) -> ExecResult:
        """Run a shell command with cwd = workdir."""

    def watch_events(self) -> list[str]:
        """Log lines for access to evaldir."""
        return []

    def policy_log(self) -> str:
        """Network requests, allowed and blocked."""
        return ""

    @abstractmethod
    def stop(self) -> None:
        """Tear down. Safe to call twice."""
