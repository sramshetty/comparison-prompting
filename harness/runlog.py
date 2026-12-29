"""One run's event log, as JSON lines."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any


def _default(o: Any):
    """JSON fallback: dataclasses as dicts, anything else as text."""
    if is_dataclass(o):
        return asdict(o)
    return str(o)


class RunLog:
    """Appends events, one line at a time, so a crash keeps the earlier ones."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(path, "a", buffering=1)
        self.t0 = time.time()

    def event(self, type_: str, **data: Any) -> None:
        """Write one event; `t` is seconds since the start."""
        rec = {"t": round(time.time() - self.t0, 3), "type": type_, **data}
        self._f.write(json.dumps(rec, default=_default) + "\n")

    def close(self) -> None:
        self._f.close()


def read_events(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
