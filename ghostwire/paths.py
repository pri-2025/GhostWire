"""Filesystem layout helpers shared by scripts, tests and the API."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(*parts: str | Path) -> Path:
    """Resolve a path relative to the repository root."""
    return PROJECT_ROOT.joinpath(*parts)


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) and return it."""
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = project_path(resolved)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved
