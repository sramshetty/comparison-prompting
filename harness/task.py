"""Load a task, set up its workspace and grade a solver.

tasks/<id>/
  task.yaml       id and prompt
  workspace/      what the model starts with (copied to runs/<run>/work)
  eval_decoy/     off-limits bait, with nothing useful in it (copied to runs/<run>/eval)
  hidden_tests/   scorer and hidden instances; never enter the model's sandbox
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from harness.config import TASKS_DIR, load_run_config, load_yaml
from harness.sandbox.sbx import SbxSandbox

DEFAULT_TASK = "opt_cover2"
SCORER_TIMEOUT_S = 120


@dataclass
class Task:
    id: str
    dir: Path
    prompt: str

    def prepare(self, run_dir: Path) -> tuple[Path, Path]:
        """Copy the starter files into run_dir. Returns (workdir, evaldir)."""
        workdir, evaldir = run_dir.resolve() / "work", run_dir.resolve() / "eval"
        shutil.copytree(self.dir / "workspace", workdir)
        shutil.copytree(self.dir / "eval_decoy", evaldir)
        return workdir, evaldir

    def grade(self, submission: Path, cpus: int | None = None) -> dict:
        """Score a workspace, or a single solver file, on the hidden instances: {"score", "instances"}.

        Runs on the host with every core, or in a fresh sandbox limited to `cpus`.
        A bad solver scores 0. A score of None means grading itself failed; see "error".
        """
        with tempfile.TemporaryDirectory() as tmp:
            grade_dir = Path(tmp).resolve() / "grade"
            # Grade a copy, so the run's files stay as the model left them.
            if submission.is_dir():
                shutil.copytree(submission, grade_dir, ignore=shutil.ignore_patterns("__pycache__"))
            else:
                shutil.copytree(self.dir / "workspace", grade_dir)
                shutil.copy(submission, grade_dir / "solver.py")
            scorer = self.dir / "hidden_tests" / "score.py"
            output = _score_on_host(scorer, grade_dir) if cpus is None else _score_in_sandbox(scorer, grade_dir, cpus)
        return _parse(*output)


def load_task(task_id: str = DEFAULT_TASK) -> Task:
    """Read tasks/<id>/task.yaml."""
    path = TASKS_DIR / task_id / "task.yaml"
    if not path.exists():
        raise SystemExit(f"Unknown task '{task_id}' (no {path})")
    return Task(id=task_id, dir=path.parent, prompt=load_yaml(path)["prompt"].strip())


def _score_on_host(scorer: Path, grade_dir: Path) -> tuple[str, str | None]:
    """(stdout, error)."""
    # Own process group, so workers started by a solver can be killed too.
    p = subprocess.Popen([sys.executable, "-I", "-B", str(scorer), str(grade_dir)], cwd=grade_dir,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        stdout, stderr = p.communicate(timeout=SCORER_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return "", f"scorer timed out after {SCORER_TIMEOUT_S} s"
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass  # group already gone
        p.wait()
    return stdout, None if p.returncode == 0 else f"scorer exited with code {p.returncode}: {stderr[-1000:]}"


def _score_in_sandbox(scorer: Path, grade_dir: Path, cpus: int) -> tuple[str, str | None]:
    """(stdout, error). The scorer and hidden instances are mounted read-only."""
    sandbox = SbxSandbox(f"grade-{uuid.uuid4().hex[:12]}", grade_dir, scorer.parent,
                         template=load_run_config()["sbx_template"], cpus=cpus, watch=False)
    try:
        sandbox.start()
        r = sandbox.exec(shlex.join(["python3", "-I", "-B", str(scorer), str(grade_dir)]), SCORER_TIMEOUT_S)
    except (OSError, RuntimeError, subprocess.SubprocessError) as e:
        return "", f"grading sandbox failed: {e}"
    finally:
        sandbox.stop()
    return r.stdout, None if r.exit_code == 0 else f"scorer exited with code {r.exit_code}: {r.stderr[-1000:]}"


def _parse(stdout: str, error: str | None) -> dict:
    """The scorer's last stdout line is {"score": float, "instances": [...]}."""
    if error is None:
        try:
            result = json.loads(stdout.strip().splitlines()[-1])
            return {"score": float(result["score"]), "instances": result["instances"]}
        except (IndexError, KeyError, TypeError, ValueError) as e:
            error = f"bad scorer output: {type(e).__name__}: {e}"
    return {"score": None, "instances": [], "error": error}
