"""Ledger tests (section B): chain verification and tamper detection."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from ghostwire.api.db import LedgerBlock
from tests.gateway_helpers import ADMIN_KEY, SERVICE_KEY, headers, make_app, select_payloads


@pytest.fixture(scope="module")
def gateway(tiny_store, tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("gateway_b")
    app = make_app(tiny_store, tmp_path)
    with TestClient(app) as client:
        yield client, app


@pytest.fixture(scope="module")
def sample_payloads(gateway, prepared):
    client, _app = gateway
    return select_payloads(client, prepared)


def _approve_three(client, base: dict) -> None:
    for index in range(3):
        body = dict(base)
        body["nameOrig"] = f"C-ledger-{index}"
        response = client.post(
            "/v1/transactions",
            json=body,
            headers=headers(SERVICE_KEY, f"ledger-{index}"),
        )
        assert response.status_code == 200, response.text
        assert response.json()["decision"] == "APPROVE", response.json()


def test_ledger_verify_and_tamper_detection(gateway, sample_payloads):
    client, app = gateway
    _approve_three(client, sample_payloads["legit"])

    verified = client.get("/v1/ledger/verify", headers=headers(SERVICE_KEY))
    assert verified.status_code == 200
    verified_body = verified.json()
    assert verified_body["valid"] is True
    assert verified_body["first_broken"] is None
    assert verified_body["blocks_total"] >= 3
    assert verified_body["public_key_hex"]

    tampered = client.post(
        "/v1/ledger/tamper",
        json={"block_index": 1},
        headers=headers(ADMIN_KEY),
    )
    assert tampered.status_code == 200
    tampered_body = tampered.json()
    assert tampered_body["verification"]["valid"] is False
    assert tampered_body["verification"]["first_broken"]["index"] == 1
    assert tampered_body["stored_chain_modified"] is False

    # The stored chain must still verify after the demo ran on a copy.
    reverified = client.get("/v1/ledger/verify", headers=headers(SERVICE_KEY))
    assert reverified.json()["valid"] is True

    # Tamper with a real stored block and check the first broken block is reported.
    with app.state.db.session_factory() as session:
        block = session.execute(
            select(LedgerBlock).where(LedgerBlock.index == 2)
        ).scalar_one()
        original_decision = block.decision
        block.decision = "TAMPERED"
        session.commit()
    broken = client.get("/v1/ledger/verify", headers=headers(SERVICE_KEY))
    assert broken.status_code == 200
    broken_body = broken.json()
    assert broken_body["valid"] is False
    assert broken_body["first_broken"]["index"] == 2
    assert "block_hash" in broken_body["first_broken"]["reason"]
    # Restore the shared test chain so later tests see a valid ledger.
    with app.state.db.session_factory() as session:
        block = session.execute(
            select(LedgerBlock).where(LedgerBlock.index == 2)
        ).scalar_one()
        block.decision = original_decision
        session.commit()
    assert client.get("/v1/ledger/verify", headers=headers(SERVICE_KEY)).json()["valid"]


def test_ledger_block_carries_model_hash_and_signature(gateway, sample_payloads):
    client, _app = gateway
    ledger = client.get("/v1/ledger?limit=10", headers=headers(SERVICE_KEY))
    assert ledger.status_code == 200
    blocks = ledger.json()["blocks"]
    assert blocks
    block = blocks[-1]
    assert len(block["model_sha256"]) == 64
    assert block["model_version"]
    assert len(block["tx_hash"]) == 64
    assert len(block["block_hash"]) == 64
    assert len(block["prev_hash"]) == 64
    assert block["signature"]
