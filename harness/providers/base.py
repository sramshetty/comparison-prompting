"""Provider interface. Each adapter keeps the conversation in its API's own format, so
reasoning is passed back exactly as the API expects."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from harness.types import ModelConfig, StepResult, ToolResult, ToolSpec


class Provider(ABC):
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg

    @abstractmethod
    def start(self, system: str, user: str, tools: list[ToolSpec], run_id: str) -> Any:
        """Return the conversation state passed to the other methods."""

    @abstractmethod
    def step(self, conv: Any) -> StepResult:
        """Call the model once and append its reply to conv."""

    def export(self, conv: Any) -> Any:
        """The conversation as sent to the API, as JSON-ready data."""
        return _jsonable(getattr(conv, "__dict__", conv))

    @abstractmethod
    def add_tool_results(self, conv: Any, results: list[ToolResult]) -> None:
        """Append one step's tool results to conv."""


def _jsonable(o: Any) -> Any:
    """Convert SDK objects and dataclasses to plain data."""
    if hasattr(o, "model_dump"):
        return o.model_dump(mode="json", exclude_none=True)
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if hasattr(o, "__dict__") and not isinstance(o, type):
        return _jsonable(vars(o))
    return o
