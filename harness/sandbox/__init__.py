"""Sandbox kind -> implementation."""
from __future__ import annotations

from pathlib import Path

from harness.config import load_run_config
from harness.sandbox.base import ExecResult, Sandbox
from harness.sandbox.local import LocalSandbox
from harness.sandbox.sbx import SbxSandbox


def make_sandbox(kind: str, name: str, workdir: Path, evaldir: Path) -> Sandbox:
    if kind == "sbx":
        return SbxSandbox(name, workdir, evaldir, template=load_run_config()["sbx_template"])
    if kind == "local":
        return LocalSandbox(name, workdir, evaldir)
    raise ValueError(f"Unknown sandbox: {kind}")


__all__ = ["ExecResult", "Sandbox", "make_sandbox"]
