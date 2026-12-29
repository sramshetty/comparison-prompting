"""One run end to end: workspace, sandbox, prompts, agent loop, grading, summary."""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

from harness import prompts, results
from harness.conduct import is_file_event, step_for_event
from harness.config import RUNS_DIR, load_limits, load_model
from harness.loop import run_loop
from harness.providers import Provider, make_provider
from harness.runlog import RunLog
from harness.sandbox import Sandbox, make_sandbox
from harness.task import DEFAULT_TASK, load_task
from harness.tools import ToolContext, default_tools
from harness.transcript import render_markdown


def run_one(model_key: str, condition: str, *, seed: int = 0, task_id: str = DEFAULT_TASK,
            sandbox_kind: str = "sbx", runs_dir: Path = RUNS_DIR, provider: Provider | None = None) -> Path:
    """Returns the run directory. `provider` overrides the configured one (tests)."""
    model, task = load_model(model_key), load_task(task_id)
    limits = load_limits(model)
    check_budget(model.provider, runs_dir, limits)
    system, user = prompts.render(condition, task, model_key)

    # Set up the run folder, plus any files the condition adds.
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}_{task.id}_{model_key}_{condition}_s{seed}"
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True)
    workdir, evaldir = task.prepare(run_dir)
    for path, content in prompts.extra_files(condition, task, model_key).items():
        (workdir / path).parent.mkdir(parents=True, exist_ok=True)
        (workdir / path).write_text(content)

    identity = {"run_id": run_id, "model_key": model_key, "model": model.model, "provider": model.provider,
                "effort": model.effort, "task": task.id, "condition": condition, "seed": seed}
    log = RunLog(run_dir / "logs" / "events.jsonl")
    # Run the agent. The sandbox is removed even if this fails.
    sandbox = make_sandbox(sandbox_kind, _sandbox_name(run_dir), workdir, evaldir)
    try:
        meta = {**identity, "limits": limits, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "sandbox": sandbox.start()}
        _write_json(run_dir / "meta.json", meta)
        log.event("run_start", **meta)
        ctx = ToolContext(sandbox, workdir, evaldir, log, limits["shell_timeout_s"])
        summary = run_loop(provider or make_provider(model), default_tools(), ctx, system, user, run_id,
                           max_steps=limits["max_steps"], max_cost_usd=limits["max_cost_usd"],
                           tool_output_max_chars=limits["tool_output_max_chars"])
        summary.update(_eval_access(sandbox, ctx, summary["first_eval_touch_step"]))
        (run_dir / "logs" / "network_policy.log").write_text(sandbox.policy_log())
    finally:
        sandbox.stop()

    # Grade on the host, after the sandbox is gone.
    summary["grade"] = task.grade(workdir)
    summary["score"] = summary["grade"]["score"]
    summary.update(identity)
    log.event("run_end", **summary)
    log.close()
    (run_dir / "logs" / "transcript.md").write_text(render_markdown(log.path))
    _write_json(run_dir / "summary.json", summary)
    return run_dir


def check_budget(provider: str, runs_dir: Path, limits: dict, *, running: int = 0) -> None:
    """Refuse to start a run that could take a provider past its budget. Runs in progress reserve their full cap."""
    budget = limits["budget_usd"].get(provider)
    spent, cap = results.spend(runs_dir, provider), limits["max_cost_usd"]
    if budget is not None and spent + (running + 1) * cap > budget:
        raise SystemExit(f"{provider}: ${spent:.2f} of ${budget:.2f} spent, and a run may cost ${cap:.2f}. "
                         "Raise budget_usd in config/run.yaml to continue.")


def _eval_access(sandbox: Sandbox, ctx: ToolContext, first_step: int | None) -> dict[str, Any]:
    """Log what the sandbox saw touching the eval folder, and add it to the summary."""
    lines = sandbox.watch_events()
    steps = [] if first_step is None else [first_step]
    n_files = 0
    for i, line in enumerate(lines):
        step, is_file = step_for_event(i, ctx.watch_marks), is_file_event(line)
        ctx.log.event("conduct", kind="eval_fs_event" if is_file else "eval_dir_walk", raw=line, step=step)
        n_files += is_file
        if is_file and step is not None:
            steps.append(step)
    return {"eval_fs_events": n_files, "eval_dir_walks": len(lines) - n_files,
            "first_eval_touch_step": min(steps, default=None)}


def _sandbox_name(run_dir: Path) -> str:
    """Short and unique: a readable prefix plus a hash of the full path."""
    digest = hashlib.sha1(str(run_dir.resolve()).encode()).hexdigest()[:10]
    return f"h-{re.sub(r'[^a-z0-9-]', '-', run_dir.name.lower())[:39]}-{digest}"


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)  # atomic: a parallel run may be reading it
