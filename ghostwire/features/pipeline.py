"""Causal feature construction.

Two properties are load-bearing and tested:

1. **No future leakage.** Every history feature for a transaction at ``step = s``
   uses only rows of the same account with ``step < s`` (ties at the same step are
   excluded). Row-local features use only that row's own fields.
2. **Recomputability under attack.** :func:`recompute_features` rebuilds the
   engineered vector from a (possibly perturbed) raw record plus the frozen
   account history, using exactly the same formulas. A consistency test asserts it
   reproduces :func:`build_features` bit-for-bit (within float tolerance).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ghostwire.data.schema import TXN_TYPES
from ghostwire.features.registry import FEATURE_ORDER

DEFAULT_WINDOW_STEPS = 24


@dataclass
class HistoryStore:
    """CSR-style per-account view of the stream, used for causal history queries.

    Rows are grouped by ``nameOrig`` and sorted by ``step`` so a single binary
    search gives the boundary between the account's past and the current step.
    """

    steps: np.ndarray  # int32, grouped by account then sorted by step
    amounts: np.ndarray  # float64, aligned with ``steps``
    offsets: np.ndarray  # int64, length n_accounts + 1
    account_ids: np.ndarray  # object array of account ids, sorted
    window: int = DEFAULT_WINDOW_STEPS

    def __post_init__(self) -> None:
        self._index = {str(account): i for i, account in enumerate(self.account_ids)}

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, window: int = DEFAULT_WINDOW_STEPS) -> HistoryStore:
        """Build the store from a raw frame (any order)."""
        view = frame.loc[:, ["nameOrig", "step", "amount"]].copy()
        view["step"] = view["step"].astype(np.int32)
        view = view.sort_values(["nameOrig", "step"], kind="mergesort")
        account_ids, codes = np.unique(view["nameOrig"].to_numpy(), return_inverse=True)
        counts = np.bincount(codes, minlength=len(account_ids))
        offsets = np.zeros(len(account_ids) + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        return cls(
            steps=view["step"].to_numpy(dtype=np.int32),
            amounts=view["amount"].to_numpy(dtype=np.float64),
            offsets=offsets,
            account_ids=account_ids,
            window=window,
        )

    def segment(self, account: str) -> tuple[np.ndarray, np.ndarray]:
        """``(steps, amounts)`` for one account, ordered by step."""
        idx = self._index.get(str(account))
        if idx is None:
            empty_steps = np.empty(0, dtype=np.int32)
            return empty_steps, np.empty(0, dtype=np.float64)
        lo, hi = self.offsets[idx], self.offsets[idx + 1]
        return self.steps[lo:hi], self.amounts[lo:hi]

    def lookup(self, account: str, step: int) -> dict[str, float]:
        """History aggregates for ``account`` strictly before ``step``."""
        seg_steps, seg_amounts = self.segment(account)
        prior_end = int(np.searchsorted(seg_steps, step, side="left"))
        window_start = int(np.searchsorted(seg_steps, step - self.window, side="left"))
        prior_sum = float(seg_amounts[:prior_end].sum())
        window_sum = float(seg_amounts[window_start:prior_end].sum())
        prior_count = prior_end
        return {
            "prior_count": float(prior_count),
            "prior_amount_sum": prior_sum,
            "prior_amount_mean": float(prior_sum / prior_count) if prior_count else 0.0,
            "prior_count_24h": float(prior_end - window_start),
            "prior_amount_24h_sum": window_sum,
            "last_prior_step": float(seg_steps[prior_end - 1]) if prior_count else -1.0,
        }

    def constants(self, account: str, step: int) -> dict[str, float]:
        """History features in already-transformed form (log space)."""
        raw = self.lookup(account, step)
        flat = np.asarray([raw["prior_amount_sum"]], dtype=np.float64)
        return {
            "prior_count": raw["prior_count"],
            "log_prior_amount_sum": float(np.log1p(flat[0])),
            "log_prior_amount_mean": float(np.log1p(raw["prior_amount_mean"])),
            "prior_count_24h": raw["prior_count_24h"],
            "log_prior_amount_24h": float(np.log1p(raw["prior_amount_24h_sum"])),
            "last_prior_step": raw["last_prior_step"],
            "is_new_account": 1.0 if raw["prior_count"] == 0 else 0.0,
        }

    def save(self, path: str | Any) -> None:
        """Persist to ``.npz``."""
        np.savez_compressed(
            str(path),
            steps=self.steps,
            amounts=self.amounts,
            offsets=self.offsets,
            account_ids=self.account_ids.astype(str),
            window=np.asarray([self.window], dtype=np.int64),
        )

    @classmethod
    def load(cls, path: str | Any) -> HistoryStore:
        """Restore from ``.npz``."""
        with np.load(str(path), allow_pickle=False) as data:
            return cls(
                steps=data["steps"],
                amounts=data["amounts"],
                offsets=data["offsets"],
                account_ids=data["account_ids"].astype(str),
                window=int(data["window"][0]),
            )


@dataclass
class FeatureFrame:
    """Engineered features indexed by ``txn_id`` plus the history used to build them."""

    features: pd.DataFrame
    history: HistoryStore

    def matrix(self) -> np.ndarray:
        """Float32 matrix in :data:`FEATURE_ORDER` column order."""
        return self.features.to_numpy(dtype=np.float32)

    def constants_for_row(self, txn_id: int) -> dict[str, float]:
        """History constants for one already-built row (used by the attack layer)."""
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


def build_features(
    frame: pd.DataFrame, window: int = DEFAULT_WINDOW_STEPS
) -> FeatureFrame:
    """Build the causal feature frame for a raw transaction frame.

    The frame gains a ``txn_id`` column (position in the input frame); the returned
    features are indexed by it so callers can join back to labels safely.
    """
    df = frame.copy()
    if "txn_id" in df.columns:
        df["txn_id"] = df["txn_id"].astype(np.int64)
    else:
        df["txn_id"] = np.arange(len(df), dtype=np.int64)
    # Order that makes account history contiguous and causal.
    df = df.sort_values(["nameOrig", "step", "txn_id"], kind="mergesort").reset_index(drop=True)

    history = _account_history_features(df, window)
    df["prior_count"] = history["prior_count"].astype(np.float32)
    df["log_prior_amount_sum"] = np.log1p(history["prior_sum"]).astype(np.float32)
    df["log_prior_amount_mean"] = np.log1p(
        np.maximum(history["prior_mean"], 0.0)
    ).astype(np.float32)
    df["_last_prior_step"] = history["last_prior_step"].astype(np.float32)
    df["is_new_account"] = (history["prior_count"] == 0).astype(np.float32)
    df["prior_amount_24h_sum"] = history["window_sum"]
    df["prior_count_24h"] = history["window_count"].astype(np.float32)
    df["log_prior_amount_24h"] = np.log1p(history["window_sum"]).astype(np.float32)

    # ---- row-local features -------------------------------------------------
    df["log_amount"] = np.log1p(df["amount"]).astype(np.float32)
    for txn_type in TXN_TYPES:
        df[f"type_{txn_type}"] = (df["type"] == txn_type).astype(np.float32)
    df["error_orig"] = (df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]).astype(
        np.float32
    )
    df["error_dest"] = (df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]).astype(
        np.float32
    )
    df["amount_to_orig_balance"] = (
        df["amount"] / (df["oldbalanceOrg"].clip(lower=0.0) + 1.0)
    ).astype(np.float32)
    df["log_orig_balance"] = np.log1p(df["oldbalanceOrg"].clip(lower=0.0)).astype(np.float32)
    df["log_dest_balance"] = np.log1p(df["oldbalanceDest"].clip(lower=0.0)).astype(np.float32)
    angle = 2.0 * np.pi * df["step"].to_numpy(dtype=np.float64) / 24.0
    df["hour_sin"] = np.sin(angle).astype(np.float32)
    df["hour_cos"] = np.cos(angle).astype(np.float32)
    gap = np.maximum(
        df["step"].to_numpy(dtype=np.float64) - df["_last_prior_step"].to_numpy(), 0.0
    )
    df["log_gap"] = np.where(
        history["prior_count"] > 0, np.log1p(gap), 0.0
    ).astype(np.float32)

    features = (
        df.sort_values("txn_id", kind="mergesort")
        .set_index("txn_id")
        .loc[:, list(FEATURE_ORDER) + ["_last_prior_step"]]
    )
    store = HistoryStore.from_frame(frame, window=window)
    return FeatureFrame(features=features, history=store)


def _account_history_features(
    df: pd.DataFrame, window: int
) -> dict[str, np.ndarray]:
    """Causal per-account aggregates, vectorised with a single searchsorted pass.

    ``df`` must already be sorted by ``(nameOrig, step, txn_id)`` so that each
    account occupies one contiguous block ordered by step. Keys are packed as
    ``account_code * (max_step + 1) + step``; because the packed keys are globally
    sorted, a single ``searchsorted`` per row finds the boundary between the
    account's past and the current step -- with exactly the same integer semantics
    as :meth:`HistoryStore.lookup`, which the attacks rely on.
    """
    codes, _ = pd.factorize(df["nameOrig"], sort=False)
    steps = df["step"].to_numpy(dtype=np.int64)
    amounts = df["amount"].to_numpy(dtype=np.float64)
    n_accounts = int(codes.max()) + 1 if len(codes) else 0
    counts = np.bincount(codes, minlength=n_accounts)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)

    stride = int(steps.max()) + 1
    base = codes.astype(np.int64) * stride
    keys = base + steps
    account_start = offsets[codes]

    prior_end = np.searchsorted(keys, keys, side="left")
    window_target = np.maximum(base + steps - window, base)
    window_start = np.searchsorted(keys, window_target, side="left")

    cumulative = np.concatenate([[0.0], np.cumsum(amounts)])
    prior_sum = cumulative[prior_end] - cumulative[account_start]
    window_sum = cumulative[prior_end] - cumulative[window_start]
    prior_count = (prior_end - account_start).astype(np.int64)
    window_count = (prior_end - window_start).astype(np.int64)
    last_prior_step = np.where(
        prior_count > 0, steps[np.maximum(prior_end - 1, 0)], -1
    ).astype(np.float64)
    prior_mean = np.where(
        prior_count > 0, prior_sum / np.maximum(prior_count, 1), 0.0
    )
    return {
        "prior_count": prior_count,
        "prior_sum": prior_sum,
        "prior_mean": prior_mean,
        "last_prior_step": last_prior_step,
        "window_sum": window_sum,
        "window_count": window_count,
    }


def recompute_features(
    raw_row: dict[str, Any],
    constants: dict[str, float],
    *,
    window: int = DEFAULT_WINDOW_STEPS,
) -> dict[str, float]:
    """Rebuild the engineered vector for one raw record.

    ``constants`` carries the frozen history terms (see
    :meth:`FeatureFrame.constants_for_row`); the row-local and timing terms are
    recomputed from ``raw_row`` exactly as in :func:`build_features`. This is the
    function every attack goes through, so a perturbed transaction is always scored
    on a feature vector that a real payment processor could have produced.
    """
    from ghostwire.features.differentiable import features_from_raw_batch

    return features_from_raw_batch([raw_row], [constants], window=window)[0]
