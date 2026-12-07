"""Build (and cache) everything downstream code needs from the raw stream.

The cache key is the raw CSV's sha256 + the feature-relevant config, so a changed
split or window forces a rebuild instead of silently reusing stale features.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ghostwire.data.load import (
    frame_fingerprint,
    read_paysim,
    split_by_time,
    split_summary,
)
from ghostwire.data.schema import LABEL_COLUMN, Split
from ghostwire.features.pipeline import HistoryStore, build_features
from ghostwire.features.registry import FEATURE_ORDER
from ghostwire.paths import ensure_dir, project_path

META_FILE = "meta.json"


@dataclass
class PreparedData:
    """Raw stream, time splits and the causal feature table."""

    raw: pd.DataFrame
    features: pd.DataFrame
    splits: dict[str, Split]
    history: HistoryStore
    meta: dict[str, Any]

    def X(self, name: str) -> np.ndarray:
        """Feature matrix for one split, in canonical column order."""
        ids = self.splits[name].frame["txn_id"].to_numpy()
        return self.features.loc[ids, list(FEATURE_ORDER)].to_numpy(dtype=np.float32)

    def y(self, name: str) -> np.ndarray:
        """Labels for one split (evaluation only)."""
        return self.splits[name].frame[LABEL_COLUMN].to_numpy(dtype=np.int8)

    def amounts(self, name: str) -> np.ndarray:
        """Transaction amounts for one split (cost model input)."""
        return self.splits[name].frame["amount"].to_numpy(dtype=np.float64)

    def raw_split(self, name: str) -> pd.DataFrame:
        """Raw rows for one split, with their global ``txn_id``."""
        return self.splits[name].frame

    def constants(self, txn_id: int) -> dict[str, float]:
        """Frozen history constants for one transaction."""
        row = self.features.loc[txn_id]
        return {
            "prior_count": float(row["prior_count"]),
            "log_prior_amount_sum": float(row["log_prior_amount_sum"]),
            "log_prior_amount_mean": float(row["log_prior_amount_mean"]),
            "prior_count_24h": float(row["prior_count_24h"]),
            "log_prior_amount_24h": float(row["log_prior_amount_24h"]),
            "last_prior_step": float(row["_last_prior_step"]),
            "is_new_account": float(row["is_new_account"]),
        }

    def provenance(self) -> dict[str, Any]:
        """Fingerprints used in model manifests and result files."""
        return {
            "feature_fingerprint": frame_fingerprint(
                self.features.reset_index(), list(FEATURE_ORDER) + ["txn_id"]
            ),
            "raw_sha256": self.meta.get("raw_sha256", "unknown"),
            "window_steps": self.history.window,
            "n_rows": int(len(self.features)),
        }


def prepare_data(
    cfg: dict[str, Any],
    *,
    frame: pd.DataFrame | None = None,
    use_cache: bool = True,
    label: str = "paysim",
    cache_dir: str | Path | None = None,
) -> PreparedData:
    """Load the raw stream, split it in time and build (or reuse) the features."""
    window = int(cfg["features"]["velocity_window_steps"])
    if frame is None:
        raw = read_paysim(cfg["paths"]["raw_csv"])
        raw_sha = _raw_sha(cfg)
    else:
        raw = frame.copy().reset_index(drop=True)
        raw_sha = frame_fingerprint(raw)
    raw = raw.reset_index(drop=True)
    raw["txn_id"] = np.arange(len(raw), dtype=np.int64)

    cache_root = ensure_dir(cache_dir or project_path("data/processed"))
    cache_key = _cache_key(raw_sha, cfg, window)
    features_path = cache_root / f"features_{label}.parquet"
    history_path = cache_root / f"history_{label}.npz"
    meta_path = cache_root / f"{META_FILE}"

    cached = _read_meta(meta_path).get(label)
    if use_cache and cached and cached.get("cache_key") == cache_key:
        features = pd.read_parquet(features_path)
        history = HistoryStore.load(history_path)
    else:
        built = build_features(raw, window=window)
        features = built.features
        history = built.history
        features.to_parquet(features_path)
        history.save(history_path)
        meta = _read_meta(meta_path)
        meta[label] = {
            "cache_key": cache_key,
            "raw_sha256": raw_sha,
            "window": window,
            "n_rows": int(len(features)),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    splits = split_by_time(raw, cfg)
    meta_payload = {
        "raw_sha256": raw_sha,
        "window_steps": window,
        "cache_key": cache_key,
        "splits": split_summary(splits),
    }
    return PreparedData(
        raw=raw,
        features=features,
        splits=splits,
        history=history,
        meta=meta_payload,
    )


def _raw_sha(cfg: dict[str, Any]) -> str:
    from ghostwire.data.download import sha256_file

    path = project_path(cfg["paths"]["raw_csv"])
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `make data` (see docs/DATA.md)")
    return sha256_file(path)


def _cache_key(raw_sha: str, cfg: dict[str, Any], window: int) -> str:
    relevant = {
        "raw_sha256": raw_sha,
        "window": window,
        "train_fraction": cfg["split"]["train_fraction"],
        "val_fraction": cfg["split"]["val_fraction"],
    }
    return frame_fingerprint(pd.DataFrame([relevant]))


def _read_meta(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text("utf-8"))
    except json.JSONDecodeError:
        return {}
