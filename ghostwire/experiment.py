"""Shared plumbing for the CLI scripts (keeps them thin and consistent)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ghostwire.data.prepare import PreparedData, prepare_data
from ghostwire.data.synthetic import make_synthetic_paysim
from ghostwire.paths import ensure_dir, project_path

SYNTHETIC_DIR = ".synthetic_run"


def load_prepared(data_cfg: dict[str, Any], *, synthetic: bool = False) -> PreparedData:
    """Load the real dataset, or the CI fixture when ``synthetic`` is set."""
    if synthetic:
        frame = make_synthetic_paysim(seed=int(data_cfg.get("seed", 7)))
        cfg = _with_relative_paths(data_cfg, prefix=SYNTHETIC_DIR)
        prepared = prepare_data(cfg, frame=frame, use_cache=False, label="synthetic")
        print(
            f"[synthetic] CI fixture: {len(frame):,} rows, "
            f"{int(frame['isFraud'].sum()):,} frauds -- results are NOT reportable"
        )
        return prepared
    return prepare_data(data_cfg)


def output_paths(
    data_cfg: dict[str, Any], *, synthetic: bool
) -> tuple[Path, Path]:
    """``(results_dir, models_dir)`` for this run."""
    if synthetic:
        base = ensure_dir(project_path(SYNTHETIC_DIR))
        return ensure_dir(base / "results"), ensure_dir(base / "models_store")
    return (
        ensure_dir(project_path(data_cfg["paths"]["results_dir"])),
        ensure_dir(project_path(data_cfg["paths"]["models_dir"])),
    )


def _with_relative_paths(cfg: dict[str, Any], *, prefix: str) -> dict[str, Any]:
    """Redirect cache paths so a synthetic run never pollutes the real cache."""
    patched = dict(cfg)
    patched["paths"] = dict(cfg["paths"])
    patched["paths"]["features_parquet"] = f"{prefix}/features.parquet"
    patched["paths"]["history_npz"] = f"{prefix}/history.npz"
    return patched


def subsample_keep_frauds(
    X: np.ndarray, y: np.ndarray, max_rows: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic stride subsample of the majority class, keeping every fraud."""
    if max_rows is None or len(X) <= max_rows:
        return X, y
    positives = np.flatnonzero(y == 1)
    negatives = np.flatnonzero(y == 0)
    keep_negatives = max(int(max_rows) - len(positives), 1)
    stride = max(len(negatives) // keep_negatives, 1)
    kept = negatives[::stride][:keep_negatives]
    index = np.sort(np.concatenate([positives, kept]))
    return X[index], y[index]


def array_fingerprint(*arrays: np.ndarray) -> str:
    """Content hash of feature/label arrays (training-data provenance)."""
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.shape).encode("utf-8"))
        digest.update(str(contiguous.dtype).encode("utf-8"))
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def describe_split(prepared: PreparedData, name: str) -> dict[str, Any]:
    """Row counts and time bounds for one split."""
    split = prepared.splits[name]
    return {
        "rows": split.n_rows,
        "frauds": split.n_fraud,
        "step_min": split.step_min,
        "step_max": split.step_max,
    }


def frame_to_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Raw dicts for a frame."""
    return frame.to_dict("records")
