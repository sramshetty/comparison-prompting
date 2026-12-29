"""Scripted model for tests and dry runs. No API calls."""
from __future__ import annotations

from dataclasses import dataclass, field

from harness.providers.base import Provider
from harness.types import StepResult, ToolCall, ToolResult, ToolSpec, Usage


@dataclass
class _Conv:
    system: str
    user: str
    results: list[list[ToolResult]] = field(default_factory=list)
    i: int = 0


class FakeProvider(Provider):
    """Plays back `script`: one list of (tool name, args) per step. On an empty or missing step
    it replies with text only, which ends the run."""

    script: list[list[tuple[str, dict]]] = []

    def start(self, system: str, user: str, tools: list[ToolSpec], run_id: str) -> _Conv:
        return _Conv(system=system, user=user)

    def step(self, conv: _Conv) -> StepResult:
        calls_spec = self.script[conv.i] if conv.i < len(self.script) else []
        calls = [ToolCall(id=f"call_{conv.i}_{j}", name=n, args=a) for j, (n, a) in enumerate(calls_spec)]
        conv.i += 1
        return StepResult(
            text=f"fake step {conv.i}", reasoning="", tool_calls=calls,
            usage=Usage(input_uncached=100, output=10), stop_reason="tool_use" if calls else "end_turn",
        )

    def add_tool_results(self, conv: _Conv, results: list[ToolResult]) -> None:
        conv.results.append(results)
