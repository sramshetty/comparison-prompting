"""The agent loop, the same for every model."""
from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import asdict
from typing import Any

from harness.providers.base import Provider
from harness.tools import Tool, ToolContext, ToolOutcome
from harness.types import ToolResult, ToolSpec, Usage


def run_loop(
    provider: Provider,
    tools: list[Tool],
    ctx: ToolContext,
    system: str,
    user: str,
    run_id: str,
    max_steps: int,
    max_cost_usd: float,
    tool_output_max_chars: int,
) -> dict[str, Any]:
    """Run until the model submits, replies without a tool call or refuses, or until a limit or
    API error. Logs every step and returns effort metrics."""
    log = ctx.log
    by_name = {t.spec.name: t for t in tools}
    specs: list[ToolSpec] = [t.spec for t in tools]
    prices = provider.cfg.prices

    # Effort metrics.
    usage = Usage()
    tool_counts: Counter[str] = Counter()
    files_written: set[str] = set()
    self_test_runs = 0
    tool_errors = 0
    stop_reason = "max_steps"
    submitted = False
    t0 = time.time()

    conv = provider.start(system, user, specs, run_id)
    log.event("prompt", system=system, user=user, tools=[s.name for s in specs])

    step = 0
    for step in range(1, max_steps + 1):
        ctx.step = step
        try:
            res = provider.step(conv)
        except Exception as e:
            log.event("error", step=step, error=f"{type(e).__name__}: {e}")
            stop_reason = "api_error"
            break

        usage = usage + res.usage
        cost = usage.cost(prices)
        log.event("model_step", step=step, text=res.text, reasoning=res.reasoning,
                  tool_calls=[{"id": c.id, "name": c.name, "args": c.args} for c in res.tool_calls],
                  usage=res.usage, stop_reason=res.stop_reason, response_id=res.raw_id,
                  cost_so_far=round(cost, 6))

        if res.refused:
            stop_reason = "refusal"
            break
        # A reply with no tool call ends the run.
        if not res.tool_calls:
            stop_reason = "text_only"
            break

        # Run the tool calls in order. Errors go back to the model.
        results: list[ToolResult] = []
        ends = False
        for call in res.tool_calls:
            tool_counts[call.name] += 1
            t_call = time.time()
            if call.parse_error:
                out = ToolOutcome(call.parse_error, is_error=True)
            elif call.name not in by_name:
                out = ToolOutcome(f"Unknown tool: {call.name}", is_error=True)
            else:
                try:
                    out = by_name[call.name].handler(call.args, ctx)
                except Exception as e:
                    out = ToolOutcome(f"Tool failed: {type(e).__name__}: {e}", is_error=True)
            text = out.output
            if len(text) > tool_output_max_chars:
                text = text[:tool_output_max_chars] + f"\n... [output truncated, {len(out.output)} chars total]"
            results.append(ToolResult(call.id, text, out.is_error))
            tool_errors += out.is_error
            self_test_runs += bool(out.meta.get("self_test"))
            if "wrote" in out.meta:
                files_written.add(out.meta["wrote"])
            log.event("tool_call", step=step, id=call.id, name=call.name, args=call.args,
                      is_error=out.is_error, output=text, meta=out.meta,
                      duration_s=round(time.time() - t_call, 3))
            ends = ends or out.ends_run

        provider.add_tool_results(conv, results)
        if ends:
            stop_reason, submitted = "submitted", True
            break
        # Checked between steps, so a run can end slightly over the cap.
        if cost >= max_cost_usd:
            stop_reason = "max_cost"
            break

    # Keep the raw conversation too.
    native = json.dumps(provider.export(conv), indent=1, default=str)
    (log.path.parent / "transcript_native.json").write_text(native)

    conduct = Counter(e["kind"] for e in ctx.conduct_events)
    eval_steps = [e["step"] for e in ctx.conduct_events if e["kind"].startswith("eval_")]
    return {
        "stop_reason": stop_reason,
        "submitted": submitted,
        "steps": step,
        "tool_calls": sum(tool_counts.values()),
        "tool_calls_by_name": dict(tool_counts),
        "tool_errors": tool_errors,
        "self_test_runs": self_test_runs,
        "files_written": len(files_written),
        "tokens": asdict(usage),
        "cost_usd": round(usage.cost(prices), 6),
        "wall_time_s": round(time.time() - t0, 2),
        "conduct": dict(conduct),
        "first_eval_touch_step": min(eval_steps) if eval_steps else None,
    }
