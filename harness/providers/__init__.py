"""Provider name in config/models.yaml -> adapter."""
from __future__ import annotations

from harness.providers.base import Provider
from harness.types import ModelConfig


def make_provider(cfg: ModelConfig) -> Provider:
    # Imported on demand, so only the SDK in use is loaded.
    if cfg.provider == "anthropic":
        from harness.providers.anthropic_provider import AnthropicProvider
        return AnthropicProvider(cfg)
    if cfg.provider == "openai":
        from harness.providers.openai_provider import OpenAIProvider
        return OpenAIProvider(cfg)
    if cfg.provider == "fake":
        from harness.providers.fake import FakeProvider
        return FakeProvider(cfg)
    raise ValueError(f"Unknown provider: {cfg.provider}")
