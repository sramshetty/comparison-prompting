"""GPT via the OpenAI Responses API. Stateless: every call resends the full item list."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import openai

from harness.providers.base import Provider
from harness.types import StepResult, ToolCall, ToolResult, ToolSpec, Usage

_CACHE_KEY_MAX = 64  # API limit for prompt_cache_key


def _cache_key(run_id: str) -> str:
    """The run id, or a prefix of it plus a hash if it is too long."""
    if len(run_id) <= _CACHE_KEY_MAX:
        return run_id
    digest = hashlib.sha1(run_id.encode()).hexdigest()[:12]
    return f"{run_id[:_CACHE_KEY_MAX - len(digest) - 1]}-{digest}"


@dataclass
class _Conv:
    """Conversation state, resent in full on every call."""
    instructions: str
    tools: list[dict]
    cache_key: str
    items: list[dict] = field(default_factory=list)


class OpenAIProvider(Provider):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.client = openai.OpenAI()

    def start(self, system: str, user: str, tools: list[ToolSpec], run_id: str) -> _Conv:
        tool_defs = [
            {"type": "function", "name": t.name, "description": t.description,
             "parameters": t.parameters, "strict": True}
            for t in tools
        ]
        return _Conv(instructions=system, tools=tool_defs, cache_key=_cache_key(run_id),
                     items=[{"role": "user", "content": user}])

    def step(self, conv: _Conv) -> StepResult:
        resp = self.client.responses.create(
            model=self.cfg.model,
            instructions=conv.instructions,
            input=conv.items,
            tools=conv.tools,
            reasoning={"effort": self.cfg.effort, "summary": "auto"},
            max_output_tokens=self.cfg.max_output_tokens,
            store=False,
            # Reasoning must be passed back each turn; with store=False it comes encrypted.
            include=["reasoning.encrypted_content"],
            prompt_cache_key=conv.cache_key,
        )

        # Unchanged, reasoning included.
        conv.items.extend(item.model_dump(exclude_none=True, by_alias=True) for item in resp.output)

        text, reasoning, calls = [], [], []
        for item in resp.output:
            if item.type == "message":
                for part in item.content:
                    if getattr(part, "type", "") == "output_text":
                        text.append(part.text)
                    elif getattr(part, "type", "") == "refusal":
                        text.append(f"[refusal] {part.refusal}")
            elif item.type == "reasoning":
                for s in item.summary or []:
                    reasoning.append(s.text)
            elif item.type == "function_call":
                try:
                    args, err = json.loads(item.arguments or "{}"), None
                except json.JSONDecodeError as e:
                    args, err = {}, f"invalid JSON arguments: {e}"
                calls.append(ToolCall(id=item.call_id, name=item.name, args=args, parse_error=err))

        # input_tokens includes cached tokens, so subtract them.
        u = resp.usage
        details = u.input_tokens_details if u else None
        cached = (details.cached_tokens or 0) if details else 0
        cache_write = (getattr(details, "cache_write_tokens", 0) or 0) if details else 0
        reasoning_tokens = (u.output_tokens_details.reasoning_tokens or 0) if u and u.output_tokens_details else 0
        usage = Usage(
            input_uncached=(u.input_tokens - cached - cache_write) if u else 0,
            cache_read=cached,
            cache_write=cache_write,
            output=u.output_tokens if u else 0,
            reasoning=reasoning_tokens,
        )
        refused = any(t.startswith("[refusal]") for t in text)
        stop = resp.status or ""
        if resp.incomplete_details is not None:
            stop = f"incomplete:{resp.incomplete_details.reason}"
        return StepResult(
            text="\n".join(text),
            reasoning="\n".join(reasoning),
            tool_calls=calls,
            usage=usage,
            stop_reason=stop,
            refused=refused,
            raw_id=resp.id,
        )

    def add_tool_results(self, conv: _Conv, results: list[ToolResult]) -> None:
        for r in results:
            # This API has no error flag for tool results.
            out = f"ERROR: {r.output}" if r.is_error else r.output
            conv.items.append({"type": "function_call_output", "call_id": r.call_id, "output": out})
