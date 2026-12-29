"""Runs commands directly on the host, with no isolation. For tests only."""
from __future__ import annotations

import subprocess
import time

from harness.sandbox.base import ExecResult, Sandbox


class LocalSandbox(Sandbox):
    def start(self) -> dict:
        return {"kind": "local"}

    def exec(self, command: str, timeout_s: int) -> ExecResult:
        t0 = time.time()
        try:
            p = subprocess.run(["bash", "-c", command], cwd=self.workdir, capture_output=True,
                               text=True, timeout=timeout_s)
            return ExecResult(p.stdout, p.stderr, p.returncode, time.time() - t0)
        except subprocess.TimeoutExpired as e:
            return ExecResult(to_text(e.stdout), to_text(e.stderr), 124, time.time() - t0, timed_out=True)

    def stop(self) -> None:
        pass


def to_text(b) -> str:
    """Output of a timed-out command, which can be bytes or None."""
    if b is None:
        return ""
    return b.decode(errors="replace") if isinstance(b, bytes) else b
