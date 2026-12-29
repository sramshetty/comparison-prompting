"""Command line: `uv run harness ...`"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from harness import prompts, results
from harness.batch import run_parallel
from harness.config import RUNS_DIR
from harness.interrupt import interrupt_once
from harness.runner import run_one
from harness.task import load_task


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    with interrupt_once():
        args.func(args)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="harness")
    commands = parser.add_subparsers(required=True)

    run = commands.add_parser("run", help="run every condition x seed for one model, skipping finished ones")
    run.add_argument("--model", required=True, help="key in config/models.yaml")
    run.add_argument("--conditions", nargs="+", default=["baseline"], choices=prompts.list_conditions(),
                     metavar="CONDITION", help="from config/conditions.yaml (default: baseline)")
    run.add_argument("--seeds", nargs="+", type=int, default=[0], metavar="N",
                     help="replicate numbers; they label runs and don't seed the model")
    run.add_argument("--parallel", type=int, default=1, metavar="N", help="runs at once (default: 1)")
    run.add_argument("--sandbox", choices=["sbx", "local"], default="sbx",
                     help="local has no isolation; use it only with the fake model")
    run.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    run.set_defaults(func=_run)

    prompt = commands.add_parser("prompt", help="print the prompts without calling a model")
    prompt.add_argument("--model", required=True)
    prompt.add_argument("--condition", default="baseline")
    prompt.set_defaults(func=_prompt)

    grade = commands.add_parser("grade", help="score a solver file on the hidden instances")
    grade.add_argument("solver", type=Path)
    grade.add_argument("--cpus", type=int, help="grade in a sandbox with this many CPUs (default: host, all cores)")
    grade.set_defaults(func=_grade)

    table = commands.add_parser("results", help="collect finished runs into runs.csv and solvers/")
    table.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    table.add_argument("--out", type=Path, required=True, help="output folder")
    table.set_defaults(func=_results)
    return parser


def _run(args: argparse.Namespace) -> None:
    """Run each pending (condition, seed), one at a time or in parallel."""
    todo = results.pending(args.runs_dir, args.model, args.conditions, args.seeds)
    print(f"{len(todo)} runs to do")
    finished = itertools.count(1)

    def report(condition: str, seed: int, s: dict) -> None:
        print(f"[{next(finished)}/{len(todo)}] {condition} s{seed}: score={s['score']} steps={s['steps']} "
              f"cost=${s['cost_usd']:.4f} stop={s['stop_reason']}", flush=True)

    if args.parallel > 1:
        run_parallel(todo, args.model, sandbox_kind=args.sandbox, runs_dir=args.runs_dir,
                     parallel=args.parallel, report=report)
        return
    for condition, seed in todo:
        run_dir = run_one(args.model, condition, seed=seed, sandbox_kind=args.sandbox, runs_dir=args.runs_dir)
        s = json.loads((run_dir / "summary.json").read_text())
        report(condition, seed, s)
        if s["stop_reason"] == "api_error":
            raise SystemExit(f"API error; see {run_dir / 'logs' / 'transcript.md'}")


def _prompt(args: argparse.Namespace) -> None:
    """Print the system and user prompts."""
    system, user = prompts.render(args.condition, load_task(), args.model)
    print(f"=== SYSTEM ===\n{system}\n\n=== USER ===\n{user}")


def _grade(args: argparse.Namespace) -> None:
    """Print a solver's score per instance as JSON."""
    print(json.dumps(load_task().grade(args.solver, args.cpus), indent=2))


def _results(args: argparse.Namespace) -> None:
    """Export finished runs."""
    print(f"{results.export(args.runs_dir, args.out)} runs -> {args.out}")


if __name__ == "__main__":
    main()
