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


def features_from_raw_batch(
    records: list[dict[str, Any]],
    constants: list[dict[str, float]],
    *,
    window: int = 24,
) -> list[dict[str, float]]:
    """Non-differentiable convenience wrapper returning plain float dicts."""
    raw = record_to_raw_batch(records)
    hist = HistoryConstants.from_records(constants)
    with torch.no_grad():
        matrix = raw_to_features(raw, hist, window=window)
    return [
        {name: float(matrix[i, j]) for j, name in enumerate(FEATURE_ORDER)}
        for i in range(matrix.shape[0])
    ]
