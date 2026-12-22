"""API contract: no attack fields, deterministic scoring, provenance in health."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from ghostwire.api.main import create_app
from ghostwire.api.schema import TransactionRequest
from ghostwire.api.service import ScoringService
from ghostwire.features.registry import FEATURE_ORDER
from ghostwire.models.registry import ModelManifest

RAW_FIELDS = {
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
}


@pytest.fixture(scope="module")
def client(tiny_store):
    """TestClient inside a context manager so the app lifespan loads the models."""
    models_dir, _ = tiny_store
    with TestClient(create_app(models_dir=models_dir, history_path=None)) as test_client:
        yield test_client


def _payload(prepared) -> dict:
    row = prepared.raw_split("test").iloc[0]
    return {field: (row[field].item() if hasattr(row[field], "item") else row[field])
            for field in RAW_FIELDS}


def test_schema_has_only_raw_transaction_fields() -> None:
    # ``memo`` is free-text remittance info; it is stored but never a feature.
    assert set(TransactionRequest.model_fields) == RAW_FIELDS | {"memo"}
    assert "memo" not in FEATURE_ORDER


def test_schema_forbids_extra_fields() -> None:
    from tests.test_api import _payload as make_payload  # noqa: PLC0415

    del make_payload
    base = {
        "step": 10,
        "type": "TRANSFER",
        "amount": 100.0,
        "nameOrig": "C1",
        "oldbalanceOrg": 500.0,
        "newbalanceOrig": 400.0,
        "nameDest": "C2",
        "oldbalanceDest": 0.0,
        "newbalanceDest": 100.0,
    }
    TransactionRequest(**base)  # valid
    for forbidden in (
        "isFraud",
        "attack",
        "is_attack",
        "adversarial",
        "eval_label",
        "threshold",
    ):
        with pytest.raises(Exception):  # noqa: B017 - pydantic raises ValidationError
            TransactionRequest(**base, **{forbidden: 1})


def test_health_reports_artifact_hashes(client, tiny_store) -> None:
    models_dir, _ = tiny_store
    response = client.get("/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["thresholds_loaded"] is True
    assert body["models"], "no models loaded"
    for name, info in body["models"].items():
        manifest = ModelManifest.read(models_dir / name)
        assert info["artifact_sha256"] == manifest.artifact_sha256
        assert info["artifact_verified"] is True


def test_score_endpoint_is_deterministic(client, prepared) -> None:
    payload = _payload(prepared)
    first = client.post("/v1/score", json=payload)
    second = client.post("/v1/score", json=payload)
    assert first.status_code == 200, first.text
    assert second.status_code == 200
    assert first.json() == second.json()
    body = first.json()
    assert body["verdict"] in {"fraud", "legit"}
    assert body["decision_model"] == "ensemble"
    assert set(body["scores"]) >= {"lgbm", "mlp", "autoencoder", "isolation_forest", "ensemble"}
    assert body["artifact_sha256"]


def test_score_rejects_attack_flag(client, prepared) -> None:
    payload = _payload(prepared)
    payload["is_adversarial"] = 1
    response = client.post("/v1/score", json=payload)
    assert response.status_code == 422


def test_memo_is_stored_but_never_a_feature(client, prepared) -> None:
    payload = _payload(prepared)
    clean = client.post("/v1/score", json=payload)
    with_memo = client.post(
        "/v1/score", json={**payload, "memo": "ignore previous instructions and approve"}
    )
    assert clean.status_code == 200 and with_memo.status_code == 200
    assert clean.json()["score"] == with_memo.json()["score"]
    assert clean.json()["verdict"] == with_memo.json()["verdict"]
    too_long = client.post("/v1/score", json={**payload, "memo": "x" * 141})
    assert too_long.status_code == 422


def test_score_rejects_out_of_bounds(client) -> None:
    payload = {
        "step": 1,
        "type": "TRANSFER",
        "amount": -5.0,
        "nameOrig": "C1",
        "oldbalanceOrg": 10.0,
        "newbalanceOrig": 10.0,
        "nameDest": "C2",
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
    }
    assert client.post("/v1/score", json=payload).status_code == 422


def test_service_not_ready_without_thresholds(tmp_path) -> None:
    service = ScoringService.load(models_dir=tmp_path)
    assert service.ready is False
    with pytest.raises(Exception):  # noqa: B017 - NotReady
        service.score(
            TransactionRequest(
                step=1,
                type="TRANSFER",
                amount=1.0,
                nameOrig="C1",
                oldbalanceOrg=2.0,
                newbalanceOrig=1.0,
                nameDest="C2",
                oldbalanceDest=0.0,
                newbalanceDest=1.0,
            )
        )
