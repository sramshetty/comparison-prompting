"""Run up to N runs at once, each in its own process and sandbox.

Processes, not threads: Ctrl-C can then interrupt each run and let it remove its sandbox.
"""
from __future__ import annotations

import json
import multiprocessing
import os
import signal
from multiprocessing.connection import wait
from pathlib import Path
from typing import Callable

from harness.config import load_limits, load_model
from harness.interrupt import interrupt_once
from harness.runner import check_budget, run_one


def run_parallel(todo: list[tuple[str, int]], model_key: str, *, sandbox_kind: str, runs_dir: Path,
                 parallel: int, report: Callable[[str, int, dict], None]) -> None:
    """After a failure, let the runs in progress finish, start no more, then exit."""
    model = load_model(model_key)
    limits = load_limits(model)
    queue, running, failure = list(todo), {}, None
    try:
        while running or (queue and failure is None):
            # Fill the free slots.
            while queue and failure is None and len(running) < parallel:
                try:
                    check_budget(model.provider, runs_dir, limits, running=len(running))
                except SystemExit as e:
                    if not running:
                        failure = str(e)
                    break  # a finished run frees most of the budget it reserved
                condition, seed = queue.pop(0)
                print(f"start {condition} s{seed}", flush=True)
                process, pipe = _spawn(model_key, condition, seed, sandbox_kind, runs_dir)
                running[pipe] = process, condition, seed
            # Block until at least one run ends.
            for pipe in wait(list(running)) if running else []:
                process, condition, seed = running.pop(pipe)
                try:
                    run_dir, error = pipe.recv()
                except EOFError:
                    run_dir, error = None, "its process died"
                process.join()
                pipe.close()
                if run_dir is not None:
                    summary = json.loads((run_dir / "summary.json").read_text())
                    report(condition, seed, summary)
                    if summary["stop_reason"] == "api_error":
                        error = f"API error; see {run_dir / 'logs' / 'transcript.md'}"
                if error is not None:
                    failure = failure or f"{condition} s{seed}: {error}"
    except KeyboardInterrupt:
        print(f"\nStopping {len(running)} runs and removing their sandboxes...", flush=True)
        for process, _, _ in running.values():
            if process.is_alive():
                os.kill(process.pid, signal.SIGINT)
        for process, _, _ in running.values():
            process.join()
        raise
    if failure is not None:
        raise SystemExit(f"Stopped with {len(queue)} runs not started. {failure}")


def _spawn(*job):
    """Start a run in a new process. Returns (process, pipe that gets its result)."""
    context = multiprocessing.get_context("spawn")
    ours, theirs = context.Pipe(duplex=False)
    process = context.Process(target=_job, args=(theirs, *job))
    process.start()
    theirs.close()  # so recv() raises EOFError if the process dies
    return process, ours


def _job(pipe, model_key: str, condition: str, seed: int, sandbox_kind: str, runs_dir: Path) -> None:
    """Child process: do one run and send (run_dir, error)."""
    try:
        with interrupt_once():
            result = run_one(model_key, condition, seed=seed, sandbox_kind=sandbox_kind, runs_dir=runs_dir), None
    except BaseException as e:
        result = None, f"{type(e).__name__}: {e}"
    try:
        pipe.send(result)
    except OSError:
        pass  # the parent is gone
