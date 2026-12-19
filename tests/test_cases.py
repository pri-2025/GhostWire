"""Case-queue tests (section C): SHAP explanations, approve/reject feedback."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tests.gateway_helpers import ANALYST_KEY, SERVICE_KEY, headers, make_app, select_payloads


@pytest.fixture(scope="module")
def gateway(tiny_store, tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("gateway_c")
    app = make_app(tiny_store, tmp_path)
    with TestClient(app) as client:
        yield client, app


@pytest.fixture(scope="module")
def sample_payloads(gateway, prepared):
    client, _app = gateway
    return select_payloads(client, prepared)


def _create_case(client, fraud: dict, suffix: str) -> int:
    body = dict(fraud)
    body["nameOrig"] = f"C-case-{suffix}"
    response = client.post(
        "/v1/transactions",
        json=body,
        headers=headers(SERVICE_KEY, f"case-{suffix}"),
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["decision"] in {"REVIEW", "BLOCK"}, payload
    assert payload["case_id"] is not None
    return int(payload["case_id"])


def test_case_list_detail_and_shap(gateway, sample_payloads):
    client, _app = gateway
    case_id = _create_case(client, sample_payloads["fraud"], "detail")

    cases = client.get("/v1/cases", headers=headers(ANALYST_KEY))
    assert cases.status_code == 200
    assert any(case["id"] == case_id for case in cases.json())

    detail = client.get(f"/v1/cases/{case_id}", headers=headers(ANALYST_KEY))
    assert detail.status_code == 200
    body = detail.json()
    shap = body["shap"]
    assert shap["method"] == "tree_shap"
    assert shap["available"] is True
    assert shap["contributions"], "SHAP explanation is empty"
    assert set(shap["contributions"][0]) >= {"feature", "contribution", "value"}
    # Feature names must be the engineered feature names, not Column_N.
    names = [item["feature"] for item in shap["contributions"]]
    assert not any(name.startswith("Column_") for name in names)
    assert body["transaction"]["amount"] == sample_payloads["fraud"]["amount"]
    assert client.get("/v1/cases/999999", headers=headers(ANALYST_KEY)).status_code == 404


def test_case_approve_reject_and_feedback(gateway, sample_payloads):
    client, _app = gateway
    fraud = sample_payloads["fraud"]

    case_approve = _create_case(client, fraud, "approve")
    approved = client.post(
        f"/v1/cases/{case_approve}/approve",
        json={"note": "confirmed by analyst"},
        headers=headers(ANALYST_KEY),
    )
    assert approved.status_code == 200, approved.text
    approved_body = approved.json()
    assert approved_body["status"] == "APPROVED"
    assert approved_body["feedback"]["action"] == "approve"
    assert approved_body["feedback"]["note"] == "confirmed by analyst"
    assert approved_body["resolved_at"] is not None

    again = client.post(
        f"/v1/cases/{case_approve}/approve",
        json={"note": "second try"},
        headers=headers(ANALYST_KEY),
    )
    assert again.status_code == 409

    ledger = client.get("/v1/ledger", headers=headers(SERVICE_KEY))
    assert ledger.status_code == 200
    assert any(block["decision"] == "CASE_APPROVE" for block in ledger.json()["blocks"])
    verify = client.get("/v1/ledger/verify", headers=headers(SERVICE_KEY))
    assert verify.json()["valid"] is True

    case_reject = _create_case(client, fraud, "reject")
    rejected = client.post(
        f"/v1/cases/{case_reject}/reject",
        json={"note": "false positive"},
        headers=headers(ANALYST_KEY),
    )
    assert rejected.status_code == 200
    rejected_body = rejected.json()
    assert rejected_body["status"] == "REJECTED"
    assert rejected_body["feedback"]["action"] == "reject"
    assert rejected_body["feedback"]["note"] == "false positive"
