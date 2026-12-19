"""Shared helpers for the Phase 2 experiment scripts.

* ``load_run_config`` reads ``configs/phase2_run.yaml`` and applies the ``smoke``
  overrides when requested.
* ``load_resumable`` / ``write_result`` make each stage incremental and resumable:
  a stage skips its work when its output file is complete for the same run
  signature, and a partial file from an interrupted run is continued.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from ghostwire.config import load_config, merge

RUN_CONFIG_DEFAULT = "configs/phase2_run.yaml"


def load_run_config(path: str = RUN_CONFIG_DEFAULT, *, smoke: bool = False) -> dict[str, Any]:
    """Load the Phase 2 run config, applying the smoke overrides when ``smoke``."""
    raw = load_config(path)
    base = {key: value for key, value in raw.items() if key != "smoke"}
    if smoke:
        base = merge(base, raw.get("smoke", {}))
    base["smoke"] = bool(smoke)
    return base


def add_run_args(parser: argparse.ArgumentParser) -> None:
    """Add the shared ``--run-config``, ``--smoke`` and ``--force`` flags."""
    parser.add_argument("--run-config", default=RUN_CONFIG_DEFAULT)
    parser.add_argument("--smoke", action="store_true", help="apply the smoke overrides")
    parser.add_argument(
        "--force", action="store_true", help="ignore an existing output and run again"
    )


def make_signature(stage: str, **params: Any) -> dict[str, Any]:
    """Signature of one stage run; outputs are reused only for a matching signature."""
    return {"stage": stage, **params}


def load_resumable(
    path: Path, signature: dict[str, Any]
) -> tuple[dict[str, Any] | None, bool]:
    """Return ``(payload, complete)`` for an existing result file.

    ``payload`` is ``None`` when the file is missing, unreadable, or was written
    for a different run signature.
    """
    if not path.exists():
        return None, False
    try:
        payload = json.loads(Path(path).read_text("utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, False
    if not isinstance(payload, dict):
        return None, False
    if payload.get("run_signature") != signature:
        return None, False
    return payload, bool(payload.get("complete"))


def write_result(path: Path, payload: dict[str, Any]) -> Path:
    """Write a JSON result atomically so an interrupted run leaves a valid file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, target)
    return target


def report_skip(stage: str, path: Path, signature: dict[str, Any]) -> bool:
    """Print a skip notice when the stage output is already complete; return True."""
    _, complete = load_resumable(path, signature)
    if complete:
        print(f"[{stage}] skip: {path} already complete for this config", flush=True)
        return True
    return False
