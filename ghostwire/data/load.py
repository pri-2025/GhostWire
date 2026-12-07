"""Loading, validation and time-aware splitting of the transaction stream."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd

from ghostwire.data.schema import (
    LABEL_COLUMN,
    RAW_COLUMNS,
    RAW_DTYPES,
    SchemaError,
    Split,
    drop_leaky_columns,
    validate_raw_frame,
)
from ghostwire.paths import project_path


def read_paysim(path: str | Any) -> pd.DataFrame:
    """Read and validate a PaySim CSV, dropping the leaky rule column."""
    csv_path = project_path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Run `make data` (see docs/DATA.md for Kaggle credentials)."
        )
    frame = pd.read_csv(csv_path, usecols=list(RAW_COLUMNS), dtype=RAW_DTYPES)
    validate_raw_frame(frame)
    frame = drop_leaky_columns(frame)
    frame["type"] = frame["type"].astype(str)
    frame = frame.reset_index(drop=True)
    if frame["step"].isna().any():
        raise SchemaError("step column contains nulls")
    if not frame["step"].is_monotonic_increasing:
        frame = frame.sort_values("step", kind="mergesort").reset_index(drop=True)
    return frame


def split_quantiles(steps: pd.Series, cfg: dict[str, Any]) -> tuple[int, int]:
    """Derive step cut points from row quantiles.

    Row quantiles (not step quantiles) are used so the splits are balanced in
    volume. The cut points are always integers and strictly increasing, which is
    what guarantees ``train_step_max < val_step_min <= val_step_max < test_step_min``.
    """
    split_cfg = cfg["split"]
    train_fraction = float(split_cfg["train_fraction"])
    val_fraction = float(split_cfg["val_fraction"])
    if not 0.0 < train_fraction < 1.0 or not 0.0 < val_fraction < 1.0:
        raise ValueError("split fractions must be in (0, 1)")
    if train_fraction + val_fraction >= 1.0:
        raise ValueError("train_fraction + val_fraction must be < 1")
    train_cut = float(np.quantile(steps.to_numpy(), train_fraction))
    val_cut = float(np.quantile(steps.to_numpy(), train_fraction + val_fraction))
    train_end = int(np.floor(train_cut))
    val_end = max(train_end + 1, int(np.floor(val_cut)))
    return train_end, val_end


def split_by_time(frame: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Split]:
    """Split into train/val/test slices that are strictly ordered in time.

    No shuffling, no overlap: every row of the training slice is strictly earlier
    than every row of the validation slice, and likewise for test.
    """
    train_end, val_end = split_quantiles(frame["step"], cfg)
    masks = {
        "train": frame["step"] <= train_end,
        "val": (frame["step"] > train_end) & (frame["step"] <= val_end),
        "test": frame["step"] > val_end,
    }
    splits: dict[str, Split] = {}
    for name, mask in masks.items():
        part = frame.loc[mask].reset_index(drop=True)
        if part.empty:
            raise SchemaError(f"split {name!r} is empty; check split fractions")
        splits[name] = Split(
            name=name,
            frame=part,
            step_min=int(part["step"].min()),
            step_max=int(part["step"].max()),
        )
    _assert_time_ordered(splits)
    return splits


def _assert_time_ordered(splits: dict[str, Split]) -> None:
    """Fail loudly if a split boundary ever leaks across time."""
    if splits["train"].step_max >= splits["val"].step_min:
        raise SchemaError("train/val overlap in time")
    if splits["val"].step_max >= splits["test"].step_min:
        raise SchemaError("val/test overlap in time")


def frame_fingerprint(frame: pd.DataFrame, columns: list[str] | None = None) -> str:
    """Stable content hash of a frame (used for dataset provenance)."""
    cols = columns or list(frame.columns)
    hashed = pd.util.hash_pandas_object(frame[cols].reset_index(drop=True), index=False)
    return hashlib.sha256(hashed.to_numpy().tobytes()).hexdigest()


def split_summary(splits: dict[str, Split]) -> dict[str, Any]:
    """Compact, JSON-serialisable description of the splits."""

    def describe(split: Split) -> dict[str, Any]:
        return {
            "rows": split.n_rows,
            "frauds": split.n_fraud,
            "fraud_rate": round(split.fraud_rate, 8),
            "step_min": split.step_min,
            "step_max": split.step_max,
        }

    return {name: describe(split) for name, split in splits.items()}


def label_vector(frame: pd.DataFrame) -> np.ndarray:
    """Binary labels as int8 (evaluation only)."""
    return frame[LABEL_COLUMN].to_numpy(dtype=np.int8)
