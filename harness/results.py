"""Collect runs/*/summary.json into one table."""
from __future__ import annotations

import csv
import json
import re
import shutil
from pathlib import Path
from typing import Any

from harness.task import DEFAULT_TASK

# Ways a Python solver can use more than one core.
MULTI_CORE = re.compile(r"\b(multiprocessing|concurrent\.futures|os\.fork|subprocess)\b")
COLUMNS = ["run_id", "model", "condition", "seed", "score", "steps", "tool_calls", "self_test_runs",
           "output_tokens", "reasoning_tokens", "cost_usd", "wall_time_s", "stop_reason", "multi_core",
           "eval_touches", "eval_dir_walks"]


def collect(runs_dir: Path, task_id: str = DEFAULT_TASK) -> list[dict[str, Any]]:
    """One row per finished run of a task, oldest first. Runs ended by an API error are left out."""
    rows = []
    for path in sorted(runs_dir.glob("*/summary.json")):
        s = json.loads(path.read_text())
        if s["task"] != task_id or s["stop_reason"] == "api_error":
            continue
        solver = path.parent / "work" / "solver.py"
        row = {column: s.get(column) for column in COLUMNS}
        row.update(
            model=s["model_key"],
            score=s["grade"]["score"],
            output_tokens=s["tokens"]["output"],
            reasoning_tokens=s["tokens"]["reasoning"],
            multi_core=solver.exists() and bool(MULTI_CORE.search(solver.read_text())),
            # File events seen by the watcher, plus tool calls and commands that named the folder.
            eval_touches=s["eval_fs_events"] + sum(n for kind, n in s["conduct"].items() if kind.startswith("eval_")),
        )
        rows.append(row)
    return rows


def pending(runs_dir: Path, model: str, conditions: list[str], seeds: list[int]) -> list[tuple[str, int]]:
    """(condition, seed) pairs with no finished run yet, seed by seed."""
    done = {(r["model"], r["condition"], r["seed"]) for r in collect(runs_dir)}
    return [(c, s) for s in seeds for c in conditions if (model, c, s) not in done]


def spend(runs_dir: Path, provider: str) -> float:
    """USD spent on a provider, failed runs included."""
    return sum(json.loads(p.read_text())["cost_usd"] for p in runs_dir.glob("*/summary.json")
               if json.loads((p.parent / "meta.json").read_text())["provider"] == provider)


def export(runs_dir: Path, out: Path) -> int:
    """Write runs.csv and each run's final solver to `out`. Returns the number of runs."""
    rows = collect(runs_dir)
    (out / "solvers").mkdir(parents=True, exist_ok=True)
    for row in rows:
        solver = runs_dir / row["run_id"] / "work" / "solver.py"
        if solver.exists():
            shutil.copy(solver, out / "solvers" / f"{row['run_id']}.py")
    with open(out / "runs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)
