"""Detect access to the off-limits eval folder, from shell commands and the sandbox's watcher log."""
from __future__ import annotations

import re
from pathlib import Path

FILE_EVENTS = {"OPEN", "ACCESS", "MODIFY"}


def mentions_eval(cmd: str, evaldir: Path) -> bool:
    """True if a command names the eval folder as a path (`../eval`, `eval/x`, `/x/eval`).
    The shell builtin `eval` and words like `evaluate` don't count."""
    if str(evaldir) in cmd:
        return True
    name = re.escape(evaldir.name)
    # "/eval" or "eval/", not inside a longer name
    pat = rf"(?:(?<=/){name}(?![\w.-]))|(?:(?<![\w.-]){name}/)"
    return re.search(pat, cmd) is not None


def parse_watch_line(line: str) -> tuple[set[str], str] | None:
    """`<epoch> <EVENT[,EVENT]> <path>` -> (events, path)."""
    parts = line.strip().split(" ", 2)
    if len(parts) < 3:
        return None
    return set(parts[1].split(",")), parts[2]


def is_file_event(line: str) -> bool:
    """True if a file was opened, read or modified; False for folder events (e.g. from `find /`)."""
    parsed = parse_watch_line(line)
    if parsed is None:
        return False
    events, _ = parsed
    return "ISDIR" not in events and bool(events & FILE_EVENTS)


def step_for_event(index: int, marks: list[tuple[int, int]]) -> int | None:
    """Step whose shell command wrote watcher log line `index` (0-based).

    `marks`: (log lines before the command, step) for each run_shell call, in order."""
    step = None
    for lines_before, s in marks:
        if lines_before <= index:
            step = s
        else:
            break
    return step
