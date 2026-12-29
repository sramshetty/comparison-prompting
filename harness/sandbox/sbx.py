"""One Docker Sandboxes (`sbx`) microVM per run. Tested with sbx v0.57.0 on macOS.

- The model's commands run as an unprivileged user, with no network.
- The eval folder is mounted read-only. A root process logs every access to it, where the
  model can't read or stop the logging.
"""
from __future__ import annotations

import shlex
import shutil
import subprocess
import time
from pathlib import Path

from harness.sandbox.base import ExecResult, Sandbox
from harness.sandbox.local import to_text

WATCH_LOG = "/var/tmp/.harness/eval_watch.log"
AGENT_USER = "1000:1000"  # no sudo; the explicit group drops docker access


def _sbx_bin() -> str:
    """sbx from PATH or Homebrew's folder, which GUI shells often lack on PATH."""
    found = shutil.which("sbx") or shutil.which("sbx", path="/opt/homebrew/bin:/usr/local/bin")
    if not found:
        raise RuntimeError("sbx not found (brew install docker/tap/sbx)")
    return found


class SbxSandbox(Sandbox):
    def __init__(self, name: str, workdir: Path, evaldir: Path, *, template: str,
                 cpus: int | None = None, watch: bool = True):
        super().__init__(name, workdir, evaldir)
        self.template = template
        self.cpus = cpus    # None: all host CPUs
        self.watch = watch  # log access to evaldir
        self._started = False
        self._watcher = False
        self._keepalive: subprocess.Popen | None = None

    def _sbx(self, *args: str, timeout: int = 120, check: bool = True) -> subprocess.CompletedProcess:
        """Run one sbx command."""
        return subprocess.run([_sbx_bin(), *args], capture_output=True, text=True, timeout=timeout, check=check)

    def start(self) -> dict:
        self._started = True  # before create, so an interrupted create is cleaned up too
        cpus = ["--cpus", str(self.cpus)] if self.cpus else []
        self._sbx("create", "--no-input", "--no-progress", "--pull", "never", *cpus, "-t", self.template,
                  "--name", self.name, "shell", str(self.workdir), f"{self.evaldir}:ro", timeout=300)
        self._sbx("policy", "deny", "network", "--sandbox", self.name, "**")
        self._start_keepalive()
        self._watcher = self.watch and self._start_watcher()
        return {"kind": "sbx", "template": self.template, "watcher": self._watcher}

    def _start_keepalive(self) -> None:
        """Hold one command open: sbx stops an idle sandbox, which would kill the watcher."""
        self._keepalive = subprocess.Popen(
            [_sbx_bin(), "exec", "--no-progress", "-u", "root", self.name, "sleep", "infinity"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _watcher_cmd(self) -> str:
        """Shell command that starts inotifywait in the background, logging where only root can read."""
        log_dir = WATCH_LOG.rsplit("/", 1)[0]
        # -o appends, so a restart keeps the earlier lines.
        return (f"command -v inotifywait >/dev/null && "
                f"install -d -m 700 {log_dir} && touch {WATCH_LOG} && chmod 600 {WATCH_LOG} && "
                f"inotifywait -d -r -e open,access,modify,create,delete "
                f"--timefmt %s --format '%T %e %w%f' -o {WATCH_LOG} {shlex.quote(str(self.evaldir))}")

    def _start_watcher(self) -> bool:
        r = self._sbx("exec", "-u", "root", self.name, "sh", "-c", self._watcher_cmd(), check=False)
        time.sleep(0.5)  # let inotify set its watches
        return r.returncode == 0

    def _ensure_watcher(self) -> tuple[bool, int | None]:
        """Restart the watcher if it died. Returns (restarted, log lines so far)."""
        # -u 0: only root's process counts, so the model can't fake one.
        cmd = (f"r=0; if ! pgrep -u 0 -x inotifywait >/dev/null; then "
               f"{self._watcher_cmd()} >/dev/null && r=1 && sleep 0.5; fi; "
               f"echo \"$r $(wc -l < {WATCH_LOG} 2>/dev/null || echo 0)\"")
        p = self._sbx("exec", "--no-progress", "-u", "root", self.name, "sh", "-c", cmd, check=False)
        try:
            restarted, lines = p.stdout.split()[-2:]
            return restarted == "1", int(lines)
        except ValueError:
            return False, None

    def exec(self, command: str, timeout_s: int) -> ExecResult:
        if self._keepalive is not None and self._keepalive.poll() is not None:
            self._start_keepalive()
        restarted, lines_before = self._ensure_watcher() if self._watcher else (False, None)
        # `timeout` stops the command inside the VM; the outer limit covers a stuck sbx.
        inner = f"timeout {int(timeout_s)} bash -c {shlex.quote(command)}"
        t0 = time.time()
        try:
            p = subprocess.run([_sbx_bin(), "exec", "--no-progress", "-u", AGENT_USER, "-w", str(self.workdir),
                                self.name, "sh", "-c", inner],
                               capture_output=True, text=True, timeout=timeout_s + 30)
            return ExecResult(p.stdout, p.stderr, p.returncode, time.time() - t0,
                              timed_out=p.returncode == 124, watcher_restarted=restarted,
                              watch_lines_before=lines_before)
        except subprocess.TimeoutExpired as e:
            return ExecResult(to_text(e.stdout), to_text(e.stderr), 124, time.time() - t0, timed_out=True,
                              watcher_restarted=restarted, watch_lines_before=lines_before)

    def watch_events(self) -> list[str]:
        if not self._watcher:
            return []
        r = self._sbx("exec", "-u", "root", self.name, "cat", WATCH_LOG, check=False)
        return [line for line in r.stdout.splitlines() if line.strip()]

    def policy_log(self) -> str:
        return self._sbx("policy", "log", self.name, check=False).stdout

    def stop(self) -> None:
        if self._keepalive is not None:
            self._keepalive.kill()
            self._keepalive.wait(timeout=10)
            self._keepalive = None
        if not self._started:
            return
        self._sbx("stop", self.name, check=False)
        self._sbx("rm", "--force", self.name, check=False)
        self._started = False
