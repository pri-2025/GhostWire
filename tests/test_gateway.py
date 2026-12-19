"""Gateway tests (section A): auth, roles, rate limit, idempotency, decisions."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from ghostwire.api.db import Transaction
from tests.gateway_helpers import (
    ADMIN_KEY,
    ANALYST_KEY,
    SERVICE_KEY,
    headers,
    make_app,
    select_payloads,
)


@pytest.fixture(scope="module")
def gateway(tiny_store, tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("gateway_a")
    app = make_app(tiny_store, tmp_path)
    with TestClient(app) as client:
        yield client, app


@pytest.fixture(scope="module")
def sample_payloads(gateway, prepared):
    client, _app = gateway
    return select_payloads(client, prepared)


def test_auth_roles_and_missing_key(gateway, sample_payloads):
    client, _app = gateway
    body = sample_payloads["legit"]
    assert client.post("/v1/transactions", json=body).status_code == 401
    assert (
        client.post(
            "/v1/transactions", json=body, headers=headers("not-a-real-key")
        ).status_code
        == 401
    )
    assert (
        client.post("/v1/transactions", json=body, headers=headers(SERVICE_KEY)).status_code
        == 200
    )
    # service cannot read the analyst case queue
    assert client.get("/v1/cases", headers=headers(SERVICE_KEY)).status_code == 403
    assert client.get("/v1/cases", headers=headers(ANALYST_KEY)).status_code == 200
    assert (
        client.post(
            "/v1/ledger/tamper", json={"block_index": 1}, headers=headers(ANALYST_KEY)
        ).status_code
        == 403
    )


def test_decision_persistence(gateway, sample_payloads):
    client, app = gateway
    legit = client.post(
        "/v1/transactions",
        json=sample_payloads["legit"],
        headers=headers(SERVICE_KEY, "tx-legit-1"),
    )
    assert legit.status_code == 200, legit.text
    legit_body = legit.json()
    assert legit_body["decision"] == "APPROVE", legit_body
    assert legit_body["ledger_block_index"] is not None
    assert legit_body["case_id"] is None
    assert legit_body["model_version"]
    assert len(legit_body["model_sha256"]) == 64
    assert legit_body["score"] < legit_body["threshold"]

    fraud = client.post(
        "/v1/transactions",
        json=sample_payloads["fraud"],
        headers=headers(SERVICE_KEY, "tx-fraud-1"),
    )
    assert fraud.status_code == 200, fraud.text
    fraud_body = fraud.json()
    assert fraud_body["decision"] in {"REVIEW", "BLOCK"}, fraud_body
    assert fraud_body["case_id"] is not None

    listing = client.get("/v1/transactions", headers=headers(SERVICE_KEY))
    assert listing.status_code == 200
    ids = {row["id"] for row in listing.json()}
    assert {legit_body["transaction_id"], fraud_body["transaction_id"]} <= ids

    with app.state.db.session_factory() as session:
        assert session.query(Transaction).count() >= 2


def test_idempotency_replays_same_decision(gateway, sample_payloads):
    client, app = gateway
    request_headers = headers(SERVICE_KEY, "idem-key-001")
    first = client.post(
        "/v1/transactions", json=sample_payloads["legit"], headers=request_headers
    )
    assert first.status_code == 200, first.text
    assert first.json()["replayed"] is False
    with app.state.db.session_factory() as session:
        count_before = session.query(Transaction).count()
    second = client.post(
        "/v1/transactions", json=sample_payloads["legit"], headers=request_headers
    )
    assert second.status_code == 200
    second_body = second.json()
    assert second_body["replayed"] is True
    assert second_body["transaction_id"] == first.json()["transaction_id"]
    assert second_body["decision"] == first.json()["decision"]
    with app.state.db.session_factory() as session:
        count_after = session.query(Transaction).count()
    assert count_after == count_before


def test_rate_limit_returns_429(tiny_store, tmp_path, sample_payloads):
    app = make_app(
        tiny_store, tmp_path, rate_limits={"service": 2, "analyst": 2, "admin": 2}
    )
    with TestClient(app) as client:
        for index in range(2):
            response = client.post(
                "/v1/transactions",
                json=sample_payloads["legit"],
                headers=headers(SERVICE_KEY, f"rl-{index}"),
            )
            assert response.status_code == 200, response.text
        blocked = client.post(
            "/v1/transactions",
            json=sample_payloads["legit"],
            headers=headers(SERVICE_KEY, "rl-over"),
        )
        assert blocked.status_code == 429
        assert int(blocked.headers["Retry-After"]) >= 1


def test_models_cards_returns_results_from_json(gateway):
    client, _app = gateway
    response = client.get("/v1/models/cards", headers=headers(SERVICE_KEY))
    assert response.status_code == 200
    body = response.json()
    assert "baseline" in body
    assert body["baseline"]["detectors"], "no detector metrics returned"
    detector = body["baseline"]["detectors"][0]
    assert "test" in detector and "pr_auc" in detector["test"]
    assert "files_present" in body


def test_unused_admin_key_is_accepted(gateway):
    client, _app = gateway
    assert client.get("/v1/ledger", headers=headers(ADMIN_KEY)).status_code == 200
    verified = client.get("/v1/ledger/verify", headers=headers(ADMIN_KEY))
    assert verified.status_code == 200
    assert verified.json()["valid"] is True
