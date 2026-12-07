"""YAML configuration loading with light validation."""

from __future__ import annotations

from typing import Any

import yaml

from ghostwire.paths import project_path


class ConfigError(ValueError):
    """Raised when a configuration file is missing or malformed."""


def resolve_config_path(name_or_path: str | Any) -> Any:
    """Resolve a config name (``data``) or path (``configs/data.yaml``)."""
    candidate = project_path(name_or_path)
    if candidate.exists():
        return candidate
    with_suffix = project_path(f"{name_or_path}.yaml")
    if with_suffix.exists():
        return with_suffix
    configs_dir = project_path("configs", f"{name_or_path}.yaml")
    if configs_dir.exists():
        return configs_dir
    raise ConfigError(f"no config file found for {name_or_path!r}")


def load_config(name_or_path: str) -> dict[str, Any]:
    """Load a YAML config into a plain dict."""
    path = resolve_config_path(name_or_path)
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a YAML mapping at the top level")
    data["_config_path"] = str(path)
    return data


def merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base`` (override wins)."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge(merged[key], value)
        else:
            merged[key] = value
    return merged
