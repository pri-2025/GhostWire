"""Differentiable mirror of the row-local half of :mod:`ghostwire.features.pipeline`.

One implementation is used by every attack:

* white-box attacks differentiate through :func:`raw_to_features`,
* black-box attacks call :func:`features_from_raw_batch` (same math, no grad),
* the consistency test asserts it reproduces the pandas pipeline exactly.

Account-history terms are passed in as frozen constants, because a single-
transaction attacker cannot rewrite transactions that already happened. The
24-hour velocity terms *do* depend on the (mutable) ``step``; they are recomputed
here by the caller for black-box attacks and held at their original values inside
the white-box gradient path (the gradient of a window count is zero almost
everywhere anyway). This asymmetry is documented in docs/THREAT_MODEL.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ghostwire.data.schema import TXN_TYPES
from ghostwire.features.registry import FEATURE_ORDER

HISTORY_KEYS: tuple[str, ...] = (
    "prior_count",
    "log_prior_amount_sum",
    "log_prior_amount_mean",
    "prior_count_24h",
    "log_prior_amount_24h",
    "last_prior_step",
    "is_new_account",
)


@dataclass
class RawBatch:
    """Tensors describing a batch of raw transactions (one row per transaction)."""

    amount: torch.Tensor
    step: torch.Tensor
    type_onehot: torch.Tensor  # [B, 5] in TXN_TYPES order
    oldbalance_org: torch.Tensor
    newbalance_orig: torch.Tensor
    oldbalance_dest: torch.Tensor
    newbalance_dest: torch.Tensor

    def to(self, device: torch.device) -> RawBatch:
        """Move every tensor to ``device``."""
        return RawBatch(**{k: v.to(device) for k, v in self.__dict__.items()})


@dataclass
class HistoryConstants:
    """Frozen per-row history terms, shape ``[B]`` each."""

    prior_count: torch.Tensor
    log_prior_amount_sum: torch.Tensor
    log_prior_amount_mean: torch.Tensor
    prior_count_24h: torch.Tensor
    log_prior_amount_24h: torch.Tensor
    last_prior_step: torch.Tensor
    is_new_account: torch.Tensor

    @classmethod
    def from_records(cls, records: list[dict[str, float]]) -> HistoryConstants:
        """Stack per-row constants dicts into tensors."""
        cols = {
            key: torch.tensor([float(rec[key]) for rec in records], dtype=torch.float32)
            for key in HISTORY_KEYS
        }
        return cls(**cols)

    def index_select(self, index: torch.Tensor) -> HistoryConstants:
        """Gather a subset of rows (used to rebuild constants for a perturbed step)."""
        return HistoryConstants(**{k: v[index] for k, v in self.__dict__.items()})


def _one_hot_type(type_onehot: torch.Tensor, txn_type: str) -> torch.Tensor:
    return type_onehot[:, TXN_TYPES.index(txn_type)]


def raw_to_features(
    raw: RawBatch,
    history: HistoryConstants,
    *,
    window: int = 24,
) -> torch.Tensor:
    """Map raw transaction tensors to the engineered feature matrix ``[B, 20]``.

    Arithmetic is carried out in float64 and rounded to the input dtype at the end.
    That matters for ``error_orig``/``error_dest``: they are differences of large
    balances, and float32 would leave a ~1e-3 rounding residual where the training
    pipeline (float64 pandas) has an exact zero. Autograd works through float64, so
    gradients are unaffected.
    """
    dtype = raw.amount.dtype
    amount = raw.amount.to(torch.float64).clamp(min=0.0)
    step = raw.step.to(torch.float64)
    old_org = raw.oldbalance_org.to(torch.float64).clamp(min=0.0)
    new_org = raw.newbalance_orig.to(torch.float64)
    old_dest = raw.oldbalance_dest.to(torch.float64).clamp(min=0.0)
    new_dest = raw.newbalance_dest.to(torch.float64)
    type_onehot = raw.type_onehot.to(torch.float64)
    hist = HistoryConstants(
        **{k: v.to(torch.float64) for k, v in history.__dict__.items()}
    )

    feats = {
        "log_amount": torch.log1p(amount),
        **{
            f"type_{txn_type}": _one_hot_type(type_onehot, txn_type)
            for txn_type in TXN_TYPES
        },
        "error_orig": old_org - amount - new_org,
        "error_dest": old_dest + amount - new_dest,
        "amount_to_orig_balance": amount / (old_org + 1.0),
        "log_orig_balance": torch.log1p(old_org),
        "log_dest_balance": torch.log1p(old_dest),
        "hour_sin": torch.sin(2.0 * torch.pi * step / 24.0),
        "hour_cos": torch.cos(2.0 * torch.pi * step / 24.0),
        "log_gap": torch.where(
            hist.is_new_account > 0.5,
            torch.zeros_like(step),
            torch.log1p((step - hist.last_prior_step).clamp(min=0.0)),
        ),
        "is_new_account": hist.is_new_account,
        "prior_count": hist.prior_count,
        "log_prior_amount_sum": hist.log_prior_amount_sum,
        "log_prior_amount_mean": hist.log_prior_amount_mean,
        "prior_count_24h": hist.prior_count_24h,
        "log_prior_amount_24h": hist.log_prior_amount_24h,
    }
    return torch.stack([feats[name] for name in FEATURE_ORDER], dim=1).to(dtype)


def record_to_raw_batch(records: list[dict[str, Any]]) -> RawBatch:
    """Convert raw row dicts (PaySim column names) into tensors."""
    dtype = torch.float64
    type_lookup = torch.eye(len(TXN_TYPES), dtype=dtype)

    def col(key: str) -> torch.Tensor:
        return torch.tensor([float(rec[key]) for rec in records], dtype=dtype)

    type_indices = torch.tensor(
        [TXN_TYPES.index(str(rec["type"])) for rec in records], dtype=torch.long
    )
    return RawBatch(
        amount=col("amount"),
        step=col("step"),
        type_onehot=type_lookup[type_indices],
        oldbalance_org=col("oldbalanceOrg"),
        newbalance_orig=col("newbalanceOrig"),
        oldbalance_dest=col("oldbalanceDest"),
        newbalance_dest=col("newbalanceDest"),
    )


def feature_matrix_from_raw_batch(
    records: list[dict[str, Any]],
    constants: list[dict[str, float]],
    *,
    window: int = 24,
) -> np.ndarray:
    """Non-differentiable feature matrix (float64), mirroring :func:`raw_to_features`.

    The black-box oracle calls this once per query, so it avoids torch tensor
    construction and computes the same float64 math in NumPy.
    """
    n = len(records)
    if n == 0:
        return np.empty((0, len(FEATURE_ORDER)), dtype=np.float64)

    def col(key: str) -> np.ndarray:
        return np.fromiter((float(r[key]) for r in records), dtype=np.float64, count=n)

    amount = np.maximum(col("amount"), 0.0)
    step = col("step")
    old_org = np.maximum(col("oldbalanceOrg"), 0.0)
    new_org = col("newbalanceOrig")
    old_dest = np.maximum(col("oldbalanceDest"), 0.0)
    new_dest = col("newbalanceDest")
    type_idx = np.fromiter(
        (TXN_TYPES.index(str(r["type"])) for r in records), dtype=np.int64, count=n
    )
    onehot = np.eye(len(TXN_TYPES), dtype=np.float64)[type_idx]

    def hcol(key: str) -> np.ndarray:
        return np.fromiter((float(c[key]) for c in constants), dtype=np.float64, count=n)

    is_new = hcol("is_new_account")
    last_prior = hcol("last_prior_step")
    gap = np.maximum(step - last_prior, 0.0)
    feats: dict[str, np.ndarray] = {
        "log_amount": np.log1p(amount),
        "error_orig": old_org - amount - new_org,
        "error_dest": old_dest + amount - new_dest,
        "amount_to_orig_balance": amount / (old_org + 1.0),
        "log_orig_balance": np.log1p(old_org),
        "log_dest_balance": np.log1p(old_dest),
        "hour_sin": np.sin(2.0 * np.pi * step / 24.0),
        "hour_cos": np.cos(2.0 * np.pi * step / 24.0),
        "log_gap": np.where(is_new > 0.5, 0.0, np.log1p(gap)),
        "is_new_account": is_new,
        "prior_count": hcol("prior_count"),
        "log_prior_amount_sum": hcol("log_prior_amount_sum"),
        "log_prior_amount_mean": hcol("log_prior_amount_mean"),
        "prior_count_24h": hcol("prior_count_24h"),
        "log_prior_amount_24h": hcol("log_prior_amount_24h"),
    }
    for j, txn_type in enumerate(TXN_TYPES):
        feats[f"type_{txn_type}"] = onehot[:, j]
    return np.stack([feats[name] for name in FEATURE_ORDER], axis=1)


def features_from_raw_batch(
    records: list[dict[str, Any]],
    constants: list[dict[str, float]],
    *,
    window: int = 24,
) -> list[dict[str, float]]:
    """Non-differentiable convenience wrapper returning plain float dicts."""
    matrix = feature_matrix_from_raw_batch(records, constants, window=window)
    return [
        {name: float(matrix[i, j]) for j, name in enumerate(FEATURE_ORDER)}
        for i in range(matrix.shape[0])
    ]
