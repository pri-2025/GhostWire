"""Normalised raw-parameter attack space.

A perturbed transaction is described by five coordinates in ``[0, 1]``:

=====  ==============================================================
u[0]   amount multiplier, log-uniform over the allowed ratio
u[1]   claimed originator balance multiplier, log-uniform
u[2]   claimed destination balance shift, linear over the allowed delta
u[3]   transaction type position between the allowed types
u[4]   timing shift in hours over the allowed window
=====  ==============================================================

The space is deliberately *raw*: derived features are never free variables. Decoding
a point gives a raw record whose books balance and whose fields are inside the
threat-model bounds, so ``encode(decode(u)) == u`` and every point maps to a record
a payment gateway could actually have received.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch

from ghostwire.attacks.constraints import ThreatModel
from ghostwire.data.schema import TXN_TYPES
from ghostwire.features.differentiable import RawBatch

N_DIMS = 5


def _log_ratio_bounds(ratio: tuple[float, float], absolute_min: float = 0.0, value: float = 0.0):
    low = ratio[0] * value
    high = ratio[1] * value
    low = max(low, absolute_min if value > 0 else 0.0)
    return float(np.log(max(low, 1e-9))), float(np.log(max(high, 1e-9)))


@dataclass
class AttackSpace:
    """Vectorised encode/decode between ``[0, 1]^5`` and raw transaction records."""

    records: pd.DataFrame
    tm: ThreatModel

    def __post_init__(self) -> None:
        self.n = len(self.records)
        self.amount = self.records["amount"].to_numpy(dtype=np.float64)
        self.old_org = self.records["oldbalanceOrg"].to_numpy(dtype=np.float64)
        self.old_dest = self.records["oldbalanceDest"].to_numpy(dtype=np.float64)
        self.step = self.records["step"].to_numpy(dtype=np.float64)
        self.old_org_lo = self.tm.old_org_ratio[0] * self.old_org
        self.old_org_hi = np.maximum(self.tm.old_org_ratio[1] * self.old_org, 1e-9)
        amount_min_ratio = self.tm.amount_ratio[0]
        self.utility_feasible = np.ones(self.n, dtype=bool)
        if self.tm.min_amount_ratio is not None:
            floor = self.tm.min_amount_ratio * self.amount
            self.utility_feasible = floor <= self.old_org_hi + 1e-6
            self.amount_lo = np.maximum(self.tm.amount_abs_min, amount_min_ratio * self.amount)
            self.amount_lo = np.where(
                self.utility_feasible, np.maximum(self.amount_lo, floor), self.amount_lo
            )
        else:
            self.amount_lo = np.maximum(
                self.tm.amount_abs_min, amount_min_ratio * self.amount
            )
        self.amount_hi = self.tm.amount_ratio[1] * self.amount
        self.old_dest_lo = self.tm.old_dest_ratio[0] * self.old_dest
        self.old_dest_hi = self.tm.old_dest_ratio[1] * self.old_dest + self.tm.old_dest_abs_delta
        self.step_lo = self.step + self.tm.step_shift[0]
        self.step_hi = self.step + self.tm.step_shift[1]
        self.allowed_types = self.tm.allowed_types
        self.n_types = len(self.allowed_types)
        self.keep_original_type = bool(self.tm.keep_original_type)
        self._origin_types = self.records["type"].astype(str).to_numpy()
        self._origin_type_indices = np.array(
            [TXN_TYPES.index(str(t)) for t in self._origin_types], dtype=np.int64
        )
        # ``to_dict("records")`` costs milliseconds on a few thousand rows and the
        # black-box oracle decodes one point per query, so it is built once here.
        # ``repair_record`` copies the rows it repairs, so sharing them is safe.
        self._records: list[dict[str, Any]] = self.records.to_dict("records")

    # ------------------------------------------------------------------ encode
    def encode_origin(self) -> np.ndarray:
        """The ``[0, 1]^5`` point that reproduces each original record."""
        u = np.full((self.n, N_DIMS), 0.5, dtype=np.float32)
        u[:, 0] = self._encode_log(self.amount, self.amount_lo, self.amount_hi)
        u[:, 1] = self._encode_log(self.old_org, self.old_org_lo, self.old_org_hi)
        u[:, 2] = self._encode_linear(self.old_dest, self.old_dest_lo, self.old_dest_hi)
        types = self.records["type"].astype(str).to_numpy()
        for index, txn_type in enumerate(self.allowed_types):
            if self.keep_original_type:
                u[types == txn_type, 3] = (
                    index / (self.n_types - 1) if self.n_types > 1 else 0.5
                )
            else:
                u[types == txn_type, 3] = (
                    index / (self.n_types - 1) if self.n_types > 1 else 0.5
                )
        u[:, 4] = self._encode_linear(self.step, self.step_lo, self.step_hi)
        return u

    @staticmethod
    def _encode_log(value: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            lo = np.log(np.maximum(low, 1e-9))
            hi = np.log(np.maximum(high, 1e-9))
            span = hi - lo
            encoded = (np.log(np.maximum(value, 1e-9)) - lo) / np.where(
                np.abs(span) < 1e-9, 1.0, span
            )
        return np.clip(np.where(np.abs(span) < 1e-9, 0.5, encoded), 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _encode_linear(value: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
        span = high - low
        encoded = (value - low) / np.where(np.abs(span) < 1e-9, 1.0, span)
        return np.clip(np.where(np.abs(span) < 1e-9, 0.5, encoded), 0.0, 1.0).astype(np.float32)

    # ------------------------------------------------------------------ decode
    def decode_for_row(self, u: np.ndarray, row: int) -> list[dict[str, Any]]:
        """Decode candidate points that all belong to one original record.

        The black-box oracle queries several perturbations of the same sample; each
        must be repaired and bounded against *that* sample, not the batch position.
        """
        from ghostwire.attacks.constraints import repair_record

        u = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
        if u.ndim == 1:
            u = u[None, :]
        original = self._records[row]
        records: list[dict[str, Any]] = []
        for point in u:
            if self.keep_original_type:
                txn_type = str(original["type"])
            else:
                txn_type = self.allowed_types[
                    min(int(round(point[3] * (self.n_types - 1))), self.n_types - 1)
                ]
            candidate = {
                "amount": float(
                    np.exp(np.log(max(self.amount_lo[row], 1e-9))
                           + point[0] * self._log_span(self.amount_lo[row], self.amount_hi[row]))
                ),
                "oldbalanceOrg": float(
                    np.exp(np.log(max(self.old_org_lo[row], 1e-9))
                           + point[1] * self._log_span(self.old_org_lo[row], self.old_org_hi[row]))
                ),
                "oldbalanceDest": float(
                    self.old_dest_lo[row]
                    + point[2] * (self.old_dest_hi[row] - self.old_dest_lo[row])
                ),
                "type": txn_type,
                "step": float(
                    self.step_lo[row] + point[4] * (self.step_hi[row] - self.step_lo[row])
                ),
            }
            records.append(repair_record(candidate, original, self.tm))
        return records

    def decode(self, u: np.ndarray) -> list[dict[str, Any]]:
        """Decode to raw records (repaired, so constraints hold exactly)."""
        u = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
        if u.ndim == 1:
            u = u[None, :]
        records: list[dict[str, Any]] = []
        for row in range(u.shape[0]):
            records.extend(self.decode_for_row(u[row : row + 1], row))
        return records

    @staticmethod
    def _log_span(low: float, high: float) -> float:
        return float(np.log(max(high, 1e-9)) - np.log(max(low, 1e-9)))

    def decode_torch(self, u: torch.Tensor, *, continuous_step: bool = True) -> RawBatch:
        """Decode a batch to tensors, differentiably where possible.

        ``u[:, 3]`` is interpolated between the two allowed transaction types so the
        gradient survives; the final discrete record uses the nearest type.
        """
        float_dtype = torch.float64
        u = u.to(float_dtype).clamp(0.0, 1.0)
        amount = self._tensor(self.amount_lo, float_dtype) * torch.exp(
            u[:, 0] * self._tensor(self._log_spans(self.amount_lo, self.amount_hi), float_dtype)
        )
        old_org = self._tensor(self.old_org_lo, float_dtype) * torch.exp(
            u[:, 1] * self._tensor(self._log_spans(self.old_org_lo, self.old_org_hi), float_dtype)
        )
        amount = torch.minimum(amount, self._tensor(self.old_org_hi, float_dtype))
        old_org = torch.maximum(old_org, amount)
        old_dest = self._tensor(self.old_dest_lo, float_dtype) + u[:, 2] * self._tensor(
            self.old_dest_hi - self.old_dest_lo, float_dtype
        )
        old_dest = old_dest.clamp(min=0.0)
        new_org = (old_org - amount).clamp(min=0.0)
        new_dest = old_dest + amount
        step = self._tensor(self.step_lo, float_dtype) + u[:, 4] * self._tensor(
            self.step_hi - self.step_lo, float_dtype
        )
        if not continuous_step:
            step = torch.round(step)

        if self.keep_original_type:
            eye = torch.eye(len(TXN_TYPES), dtype=float_dtype)
            onehot = eye[torch.as_tensor(self._origin_type_indices, dtype=torch.long)]
        else:
            onehot = self._type_interpolation(u[:, 3], float_dtype)
        return RawBatch(
            amount=amount,
            step=step,
            type_onehot=onehot,
            oldbalance_org=old_org,
            newbalance_orig=new_org,
            oldbalance_dest=old_dest,
            newbalance_dest=new_dest,
        )

    def _type_interpolation(self, position: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        eye = torch.eye(len(TXN_TYPES), dtype=dtype)
        allowed_idx = [TXN_TYPES.index(t) for t in self.allowed_types]
        if self.n_types == 1:
            return eye[allowed_idx[0]].unsqueeze(0).expand(position.shape[0], -1)
        pos = position.clamp(0.0, 1.0) * (self.n_types - 1)
        lower = torch.floor(pos)
        frac = (pos - lower).unsqueeze(1)
        lower = lower.long().clamp(0, self.n_types - 2)
        left = eye[torch.tensor([allowed_idx[i] for i in range(self.n_types - 1)])[lower]]
        right = eye[torch.tensor([allowed_idx[i] for i in range(1, self.n_types)])[lower]]
        base = left * (1.0 - frac) + right * frac
        return base

    @staticmethod
    def _tensor(values: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        return torch.as_tensor(np.asarray(values, dtype=np.float64), dtype=dtype)

    @staticmethod
    def _log_spans(low: np.ndarray, high: np.ndarray) -> np.ndarray:
        return np.log(np.maximum(high, 1e-9)) - np.log(np.maximum(low, 1e-9))

    # ------------------------------------------------------------------ helpers
    def project(self, u: torch.Tensor) -> torch.Tensor:
        """Project back into the feasible box ``[0, 1]^5``."""
        return u.clamp(0.0, 1.0)

    def originals(self) -> list[dict[str, Any]]:
        """Original raw records (deep-copied dicts)."""
        return [dict(record) for record in self._records]

    def bounds_summary(self) -> dict[str, Any]:
        """Documentation-friendly description of the feasible set."""
        return {
            "amount_ratio": list(self.tm.amount_ratio),
            "old_org_ratio": list(self.tm.old_org_ratio),
            "old_dest_ratio": list(self.tm.old_dest_ratio),
            "step_shift": list(self.tm.step_shift),
            "allowed_types": list(self.allowed_types),
            "min_amount_ratio": self.tm.min_amount_ratio,
            "keep_original_type": self.keep_original_type,
            "n_dims": N_DIMS,
        }
