"""Types shared by the loop, providers and tools."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class Usage:
    """Tokens for one or more model calls. The three input fields don't overlap."""
    input_uncached: int = 0
    cache_read: int = 0
    cache_write: int = 0
    output: int = 0
    reasoning: int = 0  # subset of output

    def __add__(self, other: Usage) -> Usage:
        return Usage(*(a + b for a, b in zip(self.as_tuple(), other.as_tuple())))

    def as_tuple(self) -> tuple[int, ...]:
        return (self.input_uncached, self.cache_read, self.cache_write, self.output, self.reasoning)

    def cost(self, prices: dict[str, float]) -> float:
        """USD, with prices per 1M tokens."""
        return (
            self.input_uncached * prices["input"]
            + self.cache_read * prices["cache_read"]
            + self.cache_write * prices["cache_write"]
            + self.output * prices["output"]
        ) / 1_000_000


@dataclass
class ToolCall:
    """A tool call the model made."""
    id: str
    name: str
    args: dict[str, Any]
    parse_error: str | None = None  # the arguments weren't valid JSON


@dataclass
class ToolResult:
    """What the model gets back."""
    call_id: str
    output: str
    is_error: bool = False


@dataclass
class StepResult:
    """One model call."""
    text: str
    reasoning: str    # the provider's summary; "" if none
    tool_calls: list[ToolCall]
    usage: Usage
    stop_reason: str  # as the provider gives it
    refused: bool = False
    raw_id: str | None = None


@dataclass
class ToolSpec:
    """A tool as the model sees it."""
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class ModelConfig:
    """One entry of config/models.yaml."""
    key: str
    display_name: str
    provider: str
    model: str
    effort: str
    max_output_tokens: int
    max_cost_usd: float
    prices: dict[str, float]  # USD per 1M tokens
