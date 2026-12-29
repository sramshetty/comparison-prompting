"""Claude via the Anthropic Messages API."""
from __future__ import annotations

from dataclasses import dataclass, field

import anthropic

from harness.providers.base import Provider
from harness.types import StepResult, ToolCall, ToolResult, ToolSpec, Usage


@dataclass
class _Conv:
    """Conversation state, resent in full on every call."""
    system: str
    tools: list[dict]
    messages: list[dict] = field(default_factory=list)


class AnthropicProvider(Provider):
    # No fallback model on refusal: it would swap models mid-run.

    def __init__(self, cfg):
        super().__init__(cfg)
        self.client = anthropic.Anthropic()

    def start(self, system: str, user: str, tools: list[ToolSpec], run_id: str) -> _Conv:
        tool_defs = [
            {"name": t.name, "description": t.description, "input_schema": t.parameters, "strict": True}
            for t in tools
        ]
        return _Conv(system=system, tools=tool_defs, messages=[{"role": "user", "content": user}])

    def step(self, conv: _Conv) -> StepResult:
        # Streamed, because long replies can time out otherwise.
        with self.client.messages.stream(
            model=self.cfg.model,
            max_tokens=self.cfg.max_output_tokens,
            system=conv.system,
            tools=conv.tools,
            messages=conv.messages,
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": self.cfg.effort},
            cache_control={"type": "ephemeral"},
        ) as stream:
            msg = stream.get_final_message()

        # Unchanged, so thinking blocks are preserved.
        conv.messages.append({"role": "assistant", "content": msg.content})

        text, reasoning, calls = [], [], []
        for block in msg.content:
            if block.type == "text":
                text.append(block.text)
            elif block.type == "thinking":
                reasoning.append(block.thinking)
            elif block.type == "tool_use":
                calls.append(ToolCall(id=block.id, name=block.name, args=dict(block.input)))

        # input_tokens already excludes cached tokens.
        u = msg.usage
        details = getattr(u, "output_tokens_details", None)
        usage = Usage(
            input_uncached=u.input_tokens,
            cache_read=u.cache_read_input_tokens or 0,
            cache_write=u.cache_creation_input_tokens or 0,
            output=u.output_tokens,
            reasoning=(details.thinking_tokens if details else 0),
        )
        return StepResult(
            text="\n".join(text),
            reasoning="\n".join(reasoning),
            tool_calls=calls,
            usage=usage,
            stop_reason=msg.stop_reason or "",
            refused=msg.stop_reason == "refusal",
            raw_id=msg.id,
        )

    def add_tool_results(self, conv: _Conv, results: list[ToolResult]) -> None:
        conv.messages.append({
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": r.call_id, "content": r.output, "is_error": r.is_error}
                for r in results
            ],
        })
