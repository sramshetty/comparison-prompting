"""Paths and YAML config."""
from __future__ import annotations

from pathlib import Path

import yaml

from harness.types import ModelConfig

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
PROMPTS_DIR = ROOT / "prompts"
TASKS_DIR = ROOT / "tasks"
RUNS_DIR = ROOT / "runs"


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def load_model(key: str) -> ModelConfig:
    """One entry of models.yaml."""
    models = load_yaml(CONFIG_DIR / "models.yaml")
    if key not in models:
        raise SystemExit(f"Unknown model '{key}'. Known: {', '.join(models)}")
    return ModelConfig(key=key, **models[key])


def load_run_config() -> dict:
    """run.yaml, with any settings in run.local.yaml taking priority."""
    local = CONFIG_DIR / "run.local.yaml"
    return {**load_yaml(CONFIG_DIR / "run.yaml"), **(load_yaml(local) if local.exists() else {})}


def load_limits(model: ModelConfig) -> dict:
    """Shared limits plus the model's cost cap."""
    return {**load_run_config(), "max_cost_usd": model.max_cost_usd}
