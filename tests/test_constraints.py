"""Threat-model constraint satisfaction for perturbed records."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ghostwire.attacks.constraints import (
    ConstraintViolation,
    ThreatModel,
    assert_constraints,
    balance_bounds,
    batch_violations,
    repair_record,
)
from ghostwire.attacks.space import N_DIMS, AttackSpace
from ghostwire.config import load_config


@pytest.fixture(scope="session")
def threat_cfg() -> dict:
    return load_config("configs/threat_model.yaml")


@pytest.fixture(scope="session")
def threat_model(threat_cfg) -> ThreatModel:
    return ThreatModel.from_config(threat_cfg)


@pytest.fixture()
def space(fraud_rows, threat_model) -> AttackSpace:
    columns = [
        "step",
        "type",
        "amount",
        "nameOrig",
        "oldbalanceOrg",
        "newbalanceOrig",
        "nameDest",
        "oldbalanceDest",
        "newbalanceDest",
        "isFraud",
        "txn_id",
    ]
    return AttackSpace(fraud_rows.loc[:, columns].copy(), threat_model)


def test_repaired_records_always_satisfy_constraints(space, rng, threat_model) -> None:
    u = rng.random((len(space.records), N_DIMS))
    perturbed = space.decode(u)
    assert batch_violations(space.originals(), perturbed, threat_model) == 0


def test_origin_roundtrip_is_feasible(space, threat_model) -> None:
    origin = space.decode(space.encode_origin())
    assert batch_violations(space.originals(), origin, threat_model) == 0


def test_books_reconcile_after_repair(space, rng) -> None:
    perturbed = space.decode(rng.random((len(space.records), N_DIMS)))
    for record in perturbed:
        amount = record["amount"]
        assert abs(record["oldbalanceOrg"] - amount - record["newbalanceOrig"]) < 1e-6
        assert abs(record["oldbalanceDest"] + amount - record["newbalanceDest"]) < 1e-6
        assert amount <= record["oldbalanceOrg"] + 1e-6


def test_repair_respects_bounds(space, rng, threat_model) -> None:
    perturbed = space.decode(rng.random((len(space.records), N_DIMS)))
    for original, record in zip(space.originals(), perturbed, strict=True):
        bounds = balance_bounds(original, threat_model)
        assert bounds["amount"][1] + 1e-6 >= record["amount"] >= -1e-6
        assert record["oldbalanceOrg"] <= bounds["oldbalanceOrg"][1] + 1e-6
        assert abs(record["step"] - original["step"]) <= max(
            abs(threat_model.step_shift[0]), abs(threat_model.step_shift[1])
        )


def test_type_is_restricted(space, rng, threat_model) -> None:
    perturbed = space.decode(rng.random((len(space.records), N_DIMS)))
    for record in perturbed:
        assert record["type"] in threat_model.allowed_types


def test_assertion_rejects_tampered_balances(space, threat_model) -> None:
    original = space.originals()[0]
    tampered = dict(original)
    tampered["newbalanceOrig"] = original["newbalanceOrig"] + 1000.0
    with pytest.raises(ConstraintViolation):
        assert_constraints(original, tampered, threat_model)


def test_assertion_rejects_changed_identity(space, threat_model) -> None:
    original = space.originals()[0]
    tampered = dict(original)
    tampered["nameDest"] = "SOMEONE_ELSE"
    with pytest.raises(ConstraintViolation):
        assert_constraints(original, tampered, threat_model)


def test_assertion_rejects_step_shift_out_of_bounds(space, threat_model) -> None:
    original = space.originals()[0]
    tampered = repair_record(original, original, threat_model)
    tampered["step"] = int(original["step"]) + 50
    with pytest.raises(ConstraintViolation):
        assert_constraints(original, tampered, threat_model)


def test_torch_and_numpy_decode_agree(space, rng) -> None:
    u = rng.random((len(space.records), N_DIMS)).astype(np.float32)
    numpy_records = space.decode(u)
    torch_raw = space.decode_torch(torch.from_numpy(u), continuous_step=False)
    assert np.allclose(torch_raw.amount.numpy(), [r["amount"] for r in numpy_records], rtol=1e-4)
    assert np.allclose(
        torch_raw.step.numpy(), [r["step"] for r in numpy_records], rtol=0, atol=1e-4
    )


def test_encode_is_the_identity_for_repaired_originals(space) -> None:
    """decode(encode(x)) reproduces x, so the attack starts from a feasible point."""
    u = space.encode_origin()
    decoded = space.decode(u)
    for original, record in zip(space.originals(), decoded, strict=True):
        assert np.isclose(record["amount"], original["amount"], rtol=1e-4, atol=1e-6)
        assert int(record["step"]) == int(original["step"])
