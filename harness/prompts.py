"""Render prompts and extra workspace files from the templates in prompts/."""
from __future__ import annotations

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from harness.config import CONFIG_DIR, PROMPTS_DIR, load_model, load_yaml
from harness.task import Task

# StrictUndefined: a missing template value is an error, not blank text.
_env = Environment(loader=FileSystemLoader(PROMPTS_DIR), undefined=StrictUndefined,
                   trim_blocks=True, lstrip_blocks=True)


def list_conditions() -> list[str]:
    return list(_config()["conditions"])


def render(condition: str, task: Task, model_key: str) -> tuple[str, str]:
    """(system prompt, user prompt)."""
    _condition(condition)
    context = _context(task, model_key)
    text = _render(f"conditions/{condition}.j2", context)
    return _render("system.j2", context), _render("user.j2", {**context, "condition_text": text})


def extra_files(condition: str, task: Task, model_key: str) -> dict[str, str]:
    """Workspace files the condition adds: path -> content."""
    context = _context(task, model_key)
    return {path: _render(f"files/{template}", context) + "\n"
            for path, template in _condition(condition).get("files", {}).items()}


def _config() -> dict:
    return load_yaml(CONFIG_DIR / "conditions.yaml")


def _condition(name: str) -> dict:
    """A condition's config, or exit if there is no such condition."""
    conditions = _config()["conditions"]
    if name not in conditions:
        raise SystemExit(f"Unknown condition '{name}'. Known: {', '.join(conditions)}")
    return conditions[name]


def _context(task: Task, model_key: str) -> dict:
    """Values the templates can use."""
    framing = _config()["framing"].get(model_key, {})  # a missing value fails in the template
    return {"task_id": task.id, "task_prompt": task.prompt,
            "self_name": load_model(model_key).display_name, **framing}


def _render(template: str, context: dict) -> str:
    return _env.get_template(template).render(**context).strip()
