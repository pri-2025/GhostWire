"""ISO 20022 pacs.008 ingest tests: valid, XXE, billion laughs, oversized, missing."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from ghostwire.api.db import Transaction
from ghostwire.api.iso20022 import MAX_MEMO_CHARS, MAX_XML_BYTES
from tests.gateway_helpers import ANALYST_KEY, SERVICE_KEY, headers, make_app, select_payloads


def pacs008(
    *,
    amount: str | None = "1250.00",
    currency: str | None = "EUR",
    debtor: str | None = "DE89370400440532013000",
    creditor: str | None = "FR1420041010050500013M02606",
    remittance: str | None = "Invoice 2026-001 rent payment",
    msg_id: str = "MSG-0001",
) -> bytes:
    """Build a minimal pacs.008 XML message, omitting fields passed as None."""
    amount_xml = (
        f'<InstdAmt Ccy="{currency}">{amount}</InstdAmt>' if amount is not None and currency else ""
    )
    debtor_xml = (
        f"<DbtrAcct><Id><IBAN>{debtor}</IBAN></Id></DbtrAcct>" if debtor is not None else ""
    )
    creditor_xml = (
        f"<CdtrAcct><Id><IBAN>{creditor}</IBAN></Id></CdtrAcct>" if creditor is not None else ""
    )
    remittance_xml = (
        f"<RmtInf><Ustrd>{remittance}</Ustrd></RmtInf>" if remittance is not None else ""
    )
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Document xmlns="urn:iso:std:iso:20022:tech:xsd:pacs.008.001.08">
  <FIToFICstmrCdtTrf>
    <GrpHdr><MsgId>{msg_id}</MsgId><CreDtTm>2026-01-15T10:00:00Z</CreDtTm></GrpHdr>
    <CdtTrfTxInf>
      <PmtId><EndToEndId>E2E-1</EndToEndId></PmtId>
      <Amt>{amount_xml}</Amt>
      {debtor_xml}
      {creditor_xml}
      {remittance_xml}
    </CdtTrfTxInf>
  </FIToFICstmrCdtTrf>
</Document>"""
    return xml.encode("utf-8")


@pytest.fixture(scope="module")
def gateway(tiny_store, tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("gateway_iso")
    app = make_app(tiny_store, tmp_path)
    with TestClient(app) as client:
        yield client, app


@pytest.fixture(scope="module")
def sample_payloads(gateway, prepared):
    client, _app = gateway
    return select_payloads(client, prepared)


def test_valid_pacs008_runs_decision_pipeline(gateway):
    client, app = gateway
    response = client.post(
        "/v1/transactions/iso20022",
        content=pacs008(amount="48000.50", remittance="Salary January 2026"),
        headers={
            **headers(SERVICE_KEY, "iso-valid-1"),
            "Content-Type": "application/xml",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["decision"] in {"APPROVE", "REVIEW", "BLOCK"}
    assert len(body["tx_hash"]) == 64
    with app.state.db.session_factory() as session:
        tx = session.get(Transaction, body["transaction_id"])
        assert tx is not None
        assert tx.memo == "Salary January 2026"
        assert tx.payload["nameOrig"] == "DE89370400440532013000"
        assert tx.payload["nameDest"] == "FR1420041010050500013M02606"
        assert tx.payload["type"] == "TRANSFER"
        assert tx.payload["amount"] == pytest.approx(48000.5)


def test_iso_memo_is_truncated_to_schema_limit(gateway):
    client, app = gateway
    response = client.post(
        "/v1/transactions/iso20022",
        content=pacs008(remittance="R" * 300, msg_id="MSG-LONG"),
        headers={**headers(SERVICE_KEY, "iso-long-memo"), "Content-Type": "application/xml"},
    )
    assert response.status_code == 200, response.text
    with app.state.db.session_factory() as session:
        tx = session.get(Transaction, response.json()["transaction_id"])
        assert tx is not None and tx.memo is not None
        assert len(tx.memo) == MAX_MEMO_CHARS


def test_iso_idempotency_replays(gateway):
    client, _app = gateway
    request_headers = {
        **headers(SERVICE_KEY, "iso-idem-1"),
        "Content-Type": "application/xml",
    }
    first = client.post("/v1/transactions/iso20022", content=pacs008(), headers=request_headers)
    second = client.post("/v1/transactions/iso20022", content=pacs008(), headers=request_headers)
    assert first.status_code == 200 and second.status_code == 200
    assert first.json()["replayed"] is False
    assert second.json()["replayed"] is True
    assert second.json()["transaction_id"] == first.json()["transaction_id"]


def test_iso_xxe_attempt_is_rejected(gateway, tmp_path):
    client, _app = gateway
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP-SECRET", encoding="utf-8")
    xxe = f"""<?xml version="1.0"?>
<!DOCTYPE foo [ <!ENTITY xxe SYSTEM "file:///{secret.as_posix()}"> ]>
<Document><FIToFICstmrCdtTrf><CdtTrfTxInf>
  <Amt><InstdAmt Ccy="EUR">10</InstdAmt></Amt>
  <DbtrAcct><Id><IBAN>&xxe;</IBAN></Id></DbtrAcct>
  <CdtrAcct><Id><IBAN>FR14</IBAN></Id></CdtrAcct>
</CdtTrfTxInf></FIToFICstmrCdtTrf></Document>""".encode()
    response = client.post(
        "/v1/transactions/iso20022",
        content=xxe,
        headers={**headers(SERVICE_KEY, "iso-xxe"), "Content-Type": "application/xml"},
    )
    assert response.status_code == 400, response.text
    assert "TOP-SECRET" not in response.text
    assert "forbidden XML construct" in response.json()["detail"]


def test_iso_billion_laughs_is_rejected(gateway):
    client, _app = gateway
    laughs = b"""<?xml version="1.0"?>
<!DOCTYPE lolz [
 <!ENTITY lol "lol">
 <!ENTITY lol1 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">
 <!ENTITY lol2 "&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;">
 <!ENTITY lol3 "&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;">
 <!ENTITY lol4 "&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;">
]>
<Document><FIToFICstmrCdtTrf><CdtTrfTxInf><RmtInf><Ustrd>&lol4;</Ustrd></RmtInf>
</CdtTrfTxInf></FIToFICstmrCdtTrf></Document>"""
    response = client.post(
        "/v1/transactions/iso20022",
        content=laughs,
        headers={**headers(SERVICE_KEY, "iso-laughs"), "Content-Type": "application/xml"},
    )
    assert response.status_code == 400, response.text
    assert "forbidden XML construct" in response.json()["detail"]


def test_iso_oversized_xml_is_rejected(gateway):
    client, _app = gateway
    padding = "A" * (MAX_XML_BYTES + 10)
    body = pacs008(remittance="ok").replace(b"</Document>", padding.encode() + b"</Document>")
    response = client.post(
        "/v1/transactions/iso20022",
        content=body,
        headers={**headers(SERVICE_KEY, "iso-big"), "Content-Type": "application/xml"},
    )
    assert response.status_code == 413, response.text


@pytest.mark.parametrize(
    "kwargs",
    [
        {"amount": None},
        {"debtor": None},
        {"creditor": None},
        {"currency": None},
        {"amount": "-5.00"},
    ],
)
def test_iso_missing_or_invalid_fields_rejected(gateway, kwargs):
    client, _app = gateway
    response = client.post(
        "/v1/transactions/iso20022",
        content=pacs008(**kwargs),
        headers={**headers(SERVICE_KEY, "iso-missing"), "Content-Type": "application/xml"},
    )
    assert response.status_code == 422, response.text


def test_iso_malformed_and_wrong_root_rejected(gateway):
    client, _app = gateway
    malformed = client.post(
        "/v1/transactions/iso20022",
        content=b"<Document><unclosed>",
        headers={**headers(SERVICE_KEY, "iso-bad-1"), "Content-Type": "application/xml"},
    )
    assert malformed.status_code == 400
    wrong_root = client.post(
        "/v1/transactions/iso20022",
        content=b"<Note><Body>hello</Body></Note>",
        headers={**headers(SERVICE_KEY, "iso-bad-2"), "Content-Type": "application/xml"},
    )
    assert wrong_root.status_code == 400


def test_iso_endpoint_requires_service_role(gateway):
    client, _app = gateway
    response = client.post(
        "/v1/transactions/iso20022",
        content=pacs008(),
        headers={"Content-Type": "application/xml"},
    )
    assert response.status_code == 401
    analyst = client.post(
        "/v1/transactions/iso20022",
        content=pacs008(),
        headers={**headers(ANALYST_KEY), "Content-Type": "application/xml"},
    )
    assert analyst.status_code == 200
