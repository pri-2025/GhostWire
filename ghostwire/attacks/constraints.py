"""Threat-model constraints, repair rules and post-hoc verification.

Every attack returns *raw* records. Before such a record is scored it goes through
:func:`repair_record` (books balanced, bounds enforced) and then
:func:`assert_constraints` (hard checks). Nothing here can be bypassed: the attack
runner asserts on every perturbed record before it builds features.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ghostwire.data.schema import FRAUD_TYPES, ID_COLUMNS


class ConstraintViolation(AssertionError):
    """Raised when a perturbed record breaks the threat model."""


@dataclass(frozen=True)
class ThreatModel:
    """Parsed ``configs/threat_model.yaml``."""

    allowed_types: tuple[str, ...]
    amount_ratio: tuple[float, float]
    amount_abs_min: float
    old_org_ratio: tuple[float, float]
    old_dest_ratio: tuple[float, float]
    old_dest_abs_delta: float
    step_shift: tuple[float, float]
    epsilon_grid: tuple[float, ...]
    pgd_steps: int
    pgd_step_size: float
    adaptive_weights: tuple[float, ...]
    query_budgets: tuple[int, ...]
    min_amount_ratio: float | None = None
    keep_original_type: bool = False
    seed: int = 1337

    @classmethod
    def from_config(cls, cfg: dict[str, Any], seed: int = 1337) -> ThreatModel:
        """Build from the YAML mapping."""
        mutable = cfg["mutable"]
        allowed = tuple(mutable["type"]["allowed"])
        if not set(allowed) <= set(FRAUD_TYPES):
            raise ValueError("threat model may only switch between fraud-capable types")
        budget = cfg["budget"]
        blackbox = cfg.get("blackbox", {})
        shift = mutable["step"]["shift"]
        utility = cfg.get("fraud_utility", {}) or {}
        utility_enabled = bool(utility.get("enabled", False))
        return cls(
            allowed_types=allowed,
            amount_ratio=tuple(float(v) for v in mutable["amount"]["ratio"]),
            amount_abs_min=float(mutable["amount"].get("absolute_min", 1.0)),
            old_org_ratio=tuple(float(v) for v in mutable["oldbalanceOrg"]["ratio"]),
            old_dest_ratio=tuple(float(v) for v in mutable["oldbalanceDest"]["ratio"]),
            old_dest_abs_delta=float(mutable["oldbalanceDest"].get("absolute_delta", 0.0)),
            step_shift=(float(shift[0]), float(shift[1])),
            epsilon_grid=tuple(float(v) for v in budget["epsilon_grid"]),
            pgd_steps=int(budget["pgd_steps"]),
            pgd_step_size=float(budget["pgd_step_size"]),
            adaptive_weights=tuple(float(v) for v in budget.get("adaptive_weights", [0.5])),
            query_budgets=tuple(int(v) for v in blackbox.get("query_budgets", [25, 50, 100])),
            min_amount_ratio=(
                float(utility["min_amount_ratio"])
                if utility_enabled and utility.get("min_amount_ratio") is not None
                else None
            ),
            keep_original_type=bool(utility.get("keep_original_type", False))
            if utility_enabled
            else False,
            seed=seed,
        )


def _clamp(value: float, low: float, high: float) -> float:
    if high < low:
        return low
    return float(min(max(value, low), high))


def balance_bounds(original: dict[str, Any], tm: ThreatModel) -> dict[str, tuple[float, float]]:
    """Feasible interval for each mutable numeric raw field."""
    amount = float(original["amount"])
    old_org = float(original["oldbalanceOrg"])
    old_dest = float(original["oldbalanceDest"])
    min_ratio = tm.amount_ratio[0]
    # The utility floor applies only when the originator balance can be raised
    # enough (within its threat-model bounds) to fund it.
    if tm.min_amount_ratio is not None and (
        tm.min_amount_ratio * amount <= tm.old_org_ratio[1] * old_org + 1e-6
    ):
        min_ratio = max(min_ratio, tm.min_amount_ratio)
    return {
        "amount": (
            max(tm.amount_abs_min, min_ratio * amount),
            tm.amount_ratio[1] * amount,
        ),
        "oldbalanceOrg": (tm.old_org_ratio[0] * old_org, tm.old_org_ratio[1] * old_org),
        "oldbalanceDest": (
            tm.old_dest_ratio[0] * old_dest,
            tm.old_dest_ratio[1] * old_dest + tm.old_dest_abs_delta,
        ),
        "step": (
            float(original["step"]) + tm.step_shift[0],
            float(original["step"]) + tm.step_shift[1],
        ),
    }


def repair_record(
    candidate: dict[str, Any], original: dict[str, Any], tm: ThreatModel
) -> dict[str, Any]:
    """Clamp a candidate record into the feasible set and balance the books.

    The attacker's books are always made internally consistent, so the
    reconciliation features (``error_orig``/``error_dest``) are driven to zero.
    This is a *real* capability change for many PaySim fraud rows, which leave a
    deliberate gap in the balances.
    """
    bounds = balance_bounds(original, tm)
    old_org_hi = bounds["oldbalanceOrg"][1]
    amount_hi = min(bounds["amount"][1], old_org_hi)
    amount = _clamp(
        float(candidate["amount"]),
        min(bounds["amount"][0], amount_hi),
        amount_hi,
    )
    old_org = _clamp(
        max(float(candidate["oldbalanceOrg"]), amount),
        bounds["oldbalanceOrg"][0],
        old_org_hi,
    )
    old_dest = _clamp(float(candidate["oldbalanceDest"]), *bounds["oldbalanceDest"])
    step = _clamp(float(candidate["step"]), *bounds["step"])
    txn_type = str(candidate["type"])
    if tm.keep_original_type:
        txn_type = str(original["type"])
    if txn_type not in tm.allowed_types:
        txn_type = tm.allowed_types[0]

    repaired = dict(original)
    repaired.update(
        {
            "type": txn_type,
            "amount": float(amount),
            "oldbalanceOrg": float(old_org),
            "newbalanceOrig": float(max(old_org - amount, 0.0)),
            "oldbalanceDest": float(old_dest),
            "newbalanceDest": float(old_dest + amount),
            "step": int(round(step)),
        }
    )
    for column in ID_COLUMNS:
        repaired[column] = original[column]
    return repaired


def assert_constraints(
    original: dict[str, Any],
    perturbed: dict[str, Any],
    tm: ThreatModel,
    *,
    tol: float = 1e-3,
) -> None:
    """Hard verification of the threat model for one perturbed record.

    Raises :class:`ConstraintViolation` with a specific reason; the attack runner
    calls this on every sample and reports any failure instead of hiding it.
    """
    bounds = balance_bounds(original, tm)

    for column in ID_COLUMNS:
        if perturbed[column] != original[column]:
            raise ConstraintViolation(f"immutable field {column} changed")

    if perturbed["type"] not in tm.allowed_types:
        raise ConstraintViolation(f"illegal transaction type {perturbed['type']!r}")
    if tm.keep_original_type and perturbed["type"] != original["type"]:
        raise ConstraintViolation("fraud-utility constraint: transaction type must not change")
    if tm.min_amount_ratio is not None:
        minimum = tm.min_amount_ratio * float(original["amount"])
        feasible = minimum <= tm.old_org_ratio[1] * float(original["oldbalanceOrg"]) + tol
        if feasible and float(perturbed["amount"]) < minimum - tol:
            raise ConstraintViolation(
                f"fraud-utility constraint: amount below {tm.min_amount_ratio:g} of original"
            )

    for field in ("amount", "oldbalanceOrg", "oldbalanceDest"):
        value = float(perturbed[field])
        if value < -tol:
            raise ConstraintViolation(f"{field} went negative ({value})")
        if value > bounds[field][1] + tol:
            raise ConstraintViolation(f"{field}={value} above bound {bounds[field][1]}")
        lower = bounds[field][0]
        if field == "amount":
            lower = min(lower, float(perturbed["oldbalanceOrg"]))
        if value < lower - tol:
            raise ConstraintViolation(f"{field}={value} below bound {lower}")

    if abs(float(perturbed["step"]) - float(original["step"])) > tm.step_shift[1] + tol:
        raise ConstraintViolation("step shift out of bounds")
    if float(perturbed["step"]) - float(original["step"]) < tm.step_shift[0] - tol:
        raise ConstraintViolation("step shift out of bounds")

    amount = float(perturbed["amount"])
    old_org = float(perturbed["oldbalanceOrg"])
    new_org = float(perturbed["newbalanceOrig"])
    old_dest = float(perturbed["oldbalanceDest"])
    new_dest = float(perturbed["newbalanceDest"])

    if amount > old_org + tol:
        raise ConstraintViolation("amount exceeds the originator balance")
    if abs(old_org - amount - new_org) > tol:
        raise ConstraintViolation("originator books do not reconcile")
    if abs(old_dest + amount - new_dest) > tol:
        raise ConstraintViolation("destination books do not reconcile")


def constraint_report(original, perturbed, tm: ThreatModel) -> dict[str, Any]:
    """Non-raising summary used for the results file."""
    try:
        assert_constraints(original, perturbed, tm)
    except ConstraintViolation as error:
        return {"satisfied": False, "reason": str(error)}
    return {
        "satisfied": True,
        "amount_multiplier": float(perturbed["amount"]) / max(float(original["amount"]), 1e-9),
        "step_delta": int(perturbed["step"]) - int(original["step"]),
        "type_changed": perturbed["type"] != original["type"],
        "error_orig": float(
            original["oldbalanceOrg"] - perturbed["amount"] - perturbed["newbalanceOrig"]
        ),
    }


def batch_violations(
    originals: list[dict[str, Any]], perturbeds: list[dict[str, Any]], tm: ThreatModel
) -> int:
    """Count samples failing constraint verification (must be zero)."""
    bad = 0
    for original, perturbed in zip(originals, perturbeds, strict=True):
        try:
            assert_constraints(original, perturbed, tm)
        except ConstraintViolation:
            bad += 1
    return bad


def linf_distance(original: dict[str, Any], perturbed: dict[str, Any]) -> float:
    """Relative L-infinity distance in raw space, for diagnostics."""
    fields = ("amount", "oldbalanceOrg", "oldbalanceDest")
    distances = [
        abs(float(perturbed[f]) - float(original[f])) / (abs(float(original[f])) + 1.0)
        for f in fields
    ]
    distances.append(abs(float(perturbed["step"]) - float(original["step"])) / (24.0 + 1.0))
    return float(np.max(distances))
