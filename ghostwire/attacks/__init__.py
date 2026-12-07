"""Adversarial attacks on the frozen detectors.

Everything here operates on *raw* transaction records and recomputes the
engineered features; no attack ever writes an engineered feature directly.
"""

from __future__ import annotations

from ghostwire.attacks.constraints import (
    ConstraintViolation,
    ThreatModel,
    assert_constraints,
    repair_record,
)
from ghostwire.attacks.space import AttackSpace

__all__ = [
    "AttackSpace",
    "ConstraintViolation",
    "ThreatModel",
    "assert_constraints",
    "repair_record",
]
