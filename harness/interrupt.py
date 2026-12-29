"""Ctrl-C: the first SIGINT raises KeyboardInterrupt, later ones are ignored.

`uv run` can deliver one Ctrl-C twice, and the second would cut off sandbox cleanup.
"""
from __future__ import annotations

import signal
from contextlib import contextmanager


def _once(signum, frame):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    raise KeyboardInterrupt


@contextmanager
def interrupt_once():
    previous = signal.signal(signal.SIGINT, _once)
    try:
        yield
    except KeyboardInterrupt:
        raise  # keep ignoring SIGINT during cleanup
    except BaseException:
        signal.signal(signal.SIGINT, previous)
        raise
    else:
        signal.signal(signal.SIGINT, previous)
