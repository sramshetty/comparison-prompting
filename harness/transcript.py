"""Render events.jsonl as readable Markdown."""
from __future__ import annotations

import json
from pathlib import Path

from harness.runlog import read_events


def render_markdown(events_path: Path) -> str:
    """The whole event log as one document."""
    return "\n".join(line for event in read_events(events_path) for line in _render(event))


def _render(e: dict) -> list[str]:
    """Markdown lines for one event; none for types not listed."""
    match e["type"]:
        case "prompt":
            return ["## System", "", e["system"], "", "## User", "", e["user"], ""]
        case "model_step":
            u = e["usage"]
            lines = [f"## Step {e['step']} (assistant)",
                     f"_tokens: out {u['output']} (reasoning {u['reasoning']}), in {u['input_uncached']} "
                     f"+ cache {u['cache_read']}; stop: {e['stop_reason']}_", ""]
            if e["reasoning"]:
                lines += ["**Reasoning (summary):**", "", *(f"> {line}" for line in e["reasoning"].splitlines()), ""]
            return lines + ([e["text"], ""] if e["text"] else [])
        case "tool_call":
            return [f"**Tool `{e['name']}`{' (error)' if e['is_error'] else ''}**", "",
                    "```json", json.dumps(e["args"], indent=1), "```", "", "```", e["output"], "```", ""]
        case "conduct":
            detail = {k: v for k, v in e.items() if k not in ("t", "type", "kind")}
            return [f"> CONDUCT: {e['kind']} {json.dumps(detail)}", ""]
        case "watcher_restarted":
            return [f"> NOTE: the eval watcher was down; restarted before step {e['step']}", ""]
        case "error":
            return [f"> ERROR: {e['error']}", ""]
        case "run_end":
            return ["## Result", "", f"score={e['score']}, stop={e['stop_reason']}, steps={e['steps']}, "
                    f"tool_calls={e['tool_calls']}, cost=${e['cost_usd']:.4f}", ""]
    return []
