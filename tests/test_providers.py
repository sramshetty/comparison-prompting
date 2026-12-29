"""Adapters against real SDK response objects, with mocked clients."""
from __future__ import annotations

import json
from types import SimpleNamespace

from anthropic.types import Message
from openai.types.responses import Response

from harness.config import load_model
from harness.providers.anthropic_provider import AnthropicProvider
from harness.providers.openai_provider import OpenAIProvider, _cache_key
from harness.types import ToolResult, ToolSpec

TOOLS = [ToolSpec("read_file", "Read", {"type": "object", "properties": {"path": {"type": "string"}},
                                        "required": ["path"], "additionalProperties": False})]


def test_anthropic_adapter(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    msg = Message.model_validate({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
        "stop_reason": "tool_use", "stop_sequence": None,
        "content": [
            {"type": "thinking", "thinking": "plan it", "signature": "sig"},
            {"type": "text", "text": "Reading."},
            {"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {"path": "a.py"}},
        ],
        "usage": {"input_tokens": 10, "output_tokens": 50, "cache_read_input_tokens": 1000,
                  "cache_creation_input_tokens": 200, "output_tokens_details": {"thinking_tokens": 30}},
    })

    class _Stream:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def get_final_message(self): return msg

    p = AnthropicProvider(load_model("sonnet"))
    seen = {}
    p.client = SimpleNamespace(messages=SimpleNamespace(stream=lambda **kw: seen.update(kw) or _Stream()))
    conv = p.start("sys", "do it", TOOLS, "run1")
    r = p.step(conv)
    assert seen["thinking"]["type"] == "adaptive" and seen["output_config"] == {"effort": "high"}
    assert "temperature" not in seen and "tool_choice" not in seen
    assert r.text == "Reading." and r.reasoning == "plan it"
    assert r.tool_calls[0].args == {"path": "a.py"}
    assert (r.usage.input_uncached, r.usage.cache_read, r.usage.cache_write, r.usage.output, r.usage.reasoning) == (10, 1000, 200, 50, 30)
    assert conv.messages[-1]["content"] is msg.content
    p.add_tool_results(conv, [ToolResult("tu_1", "content")])
    assert conv.messages[-1]["content"][0]["tool_use_id"] == "tu_1"
    exported = json.loads(json.dumps(p.export(conv)))
    assert exported["messages"][1]["content"][0] == {"type": "thinking", "thinking": "plan it", "signature": "sig"}


def test_openai_adapter(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    resp = Response.model_validate({
        "id": "resp_1", "object": "response", "created_at": 0, "model": "gpt-6.2-sol",
        "status": "completed", "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "output": [
            {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "plan it"}],
             "encrypted_content": "enc"},
            {"type": "message", "id": "m_1", "role": "assistant", "status": "completed",
             "content": [{"type": "output_text", "text": "Reading.", "annotations": []}]},
            {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read_file",
             "arguments": "{\"path\": \"a.py\"}", "status": "completed"},
        ],
        "usage": {"input_tokens": 1210, "output_tokens": 50, "total_tokens": 1260,
                  "input_tokens_details": {"cached_tokens": 1000, "cache_write_tokens": 0},
                  "output_tokens_details": {"reasoning_tokens": 30}},
    })
    p = OpenAIProvider(load_model("sol"))
    seen = {}
    p.client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kw: seen.update(kw) or resp))
    conv = p.start("sys", "do it", TOOLS, "run1")
    r = p.step(conv)
    assert seen["reasoning"] == {"effort": "high", "summary": "auto"} and seen["store"] is False
    assert r.text == "Reading." and r.reasoning == "plan it"
    assert r.tool_calls[0].id == "call_1" and r.tool_calls[0].args == {"path": "a.py"}
    assert (r.usage.input_uncached, r.usage.cache_read, r.usage.output, r.usage.reasoning) == (210, 1000, 50, 30)
    assert conv.items[1]["encrypted_content"] == "enc"
    p.add_tool_results(conv, [ToolResult("call_1", "content")])
    assert conv.items[-1] == {"type": "function_call_output", "call_id": "call_1", "output": "content"}
    assert json.loads(json.dumps(p.export(conv)))["items"][1]["encrypted_content"] == "enc"


def test_openai_cache_key_fits_the_limit():
    assert _cache_key("short") == "short"
    a, b = (_cache_key("x" * 100 + f"_s{seed}") for seed in (0, 1))
    assert len(a) == len(b) == 64 and a != b
