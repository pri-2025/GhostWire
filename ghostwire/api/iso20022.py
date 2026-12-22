"""ISO 20022 ``pacs.008`` (customer credit transfer) ingest.

The parser is namespace-agnostic (it matches XML local names) and uses
``defusedxml`` so DTDs, internal entity expansion and external references are
rejected before any text is extracted. Only five things are taken from the
message: amount, currency, debtor account, creditor account and the remittance
text (``RmtInf/Ustrd``), which becomes the transaction ``memo``.

A ``pacs.008`` message carries no balances or step, so the gateway derives a
balanced credit-transfer shape for the detector: the originator is debited the
full amount (``oldbalanceOrg=amount``, ``newbalanceOrig=0``) and the creditor is
credited it (``oldbalanceDest=0``, ``newbalanceDest=amount``). The caller may
pass ``step``; it defaults to 1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from xml.etree.ElementTree import ParseError

from defusedxml import ElementTree as SafeElementTree
from defusedxml.common import DefusedXmlException

#: Hard cap on the raw XML body (bytes). Larger requests are rejected with 413.
MAX_XML_BYTES = 64 * 1024
#: Remittance text is stored as the transaction ``memo`` and capped at 140 chars.
MAX_MEMO_CHARS = 140
#: Account identifiers follow the gateway schema field length.
MAX_ACCOUNT_CHARS = 64


class Iso20022Error(ValueError):
    """Base class for ISO 20022 ingest failures."""


class Iso20022TooLargeError(Iso20022Error):
    """The XML body exceeds :data:`MAX_XML_BYTES`."""


class Iso20022MalformedError(Iso20022Error):
    """The body is not well-formed XML, uses a DTD/entity, or has the wrong root."""


class Iso20022MissingFieldError(Iso20022Error):
    """A required payment field is missing or invalid."""


@dataclass(frozen=True)
class ParsedPayment:
    """Fields extracted from one ``pacs.008`` message."""

    amount: float
    currency: str
    debtor_account: str
    creditor_account: str
    memo: str
    message_id: str | None = None


def _local(tag: str) -> str:
    """Local name of a possibly namespace-qualified tag."""
    return tag.rsplit("}", 1)[-1]


def _child(element: object, name: str) -> object | None:
    """First direct child with local name ``name``, or None."""
    for candidate in list(element):  # type: ignore[arg-type]
        if _local(candidate.tag) == name:
            return candidate
    return None


def _path(element: object, *names: str) -> object | None:
    """Walk direct children by local name; return None if any hop is missing."""
    current = element
    for name in names:
        if current is None:
            return None
        current = _child(current, name)
    return current


def _text(element: object | None) -> str:
    if element is None or element.text is None:  # type: ignore[attr-defined]
        return ""
    return str(element.text).strip()


def _account(element: object | None) -> str:
    """Extract an account id from an ``*Acct`` element (IBAN or Othr/Id)."""
    if element is None:
        return ""
    for path in (("Id", "IBAN"), ("Id", "Othr", "Id"), ("Id", "BBAN"), ("Id", "UPIC")):
        value = _text(_path(element, *path))
        if value:
            return value
    return ""


def parse_pacs008(xml_bytes: bytes, *, max_bytes: int = MAX_XML_BYTES) -> ParsedPayment:
    """Parse one ``pacs.008`` message, rejecting unsafe or incomplete input."""
    if len(xml_bytes) > max_bytes:
        raise Iso20022TooLargeError(
            f"ISO 20022 message is {len(xml_bytes)} bytes; limit is {max_bytes}"
        )
    if not xml_bytes.strip():
        raise Iso20022MalformedError("empty XML body")
    try:
        root = SafeElementTree.fromstring(xml_bytes)
    except DefusedXmlException as error:
        raise Iso20022MalformedError(
            f"forbidden XML construct ({type(error).__name__})"
        ) from error
    except ParseError as error:
        raise Iso20022MalformedError(f"malformed XML: {error}") from error
    if _local(root.tag) != "Document":
        raise Iso20022MalformedError("root element must be Document")

    message = _path(root, "FIToFICstmrCdtTrf")
    if message is None:
        raise Iso20022MissingFieldError("missing FIToFICstmrCdtTrf")
    transfer = _child(message, "CdtTrfTxInf")
    if transfer is None:
        raise Iso20022MissingFieldError("missing CdtTrfTxInf")

    amount_node = _path(transfer, "Amt", "InstdAmt")
    if amount_node is None:
        amount_node = _path(transfer, "Amt", "EqvtAmt", "Amt")
    amount_text = _text(amount_node)
    if not amount_text:
        raise Iso20022MissingFieldError("missing Amt/InstdAmt")
    try:
        amount = float(amount_text)
    except ValueError as error:
        raise Iso20022MissingFieldError(f"invalid amount {amount_text!r}") from error
    if not math.isfinite(amount) or amount <= 0.0:
        raise Iso20022MissingFieldError(
            f"amount must be positive and finite, got {amount_text!r}"
        )
    currency = str(amount_node.attrib.get("Ccy", "")).strip()  # type: ignore[attr-defined]
    if not currency:
        raise Iso20022MissingFieldError("missing currency attribute on Amt/InstdAmt")

    debtor = _account(_path(transfer, "DbtrAcct"))
    if not debtor:
        raise Iso20022MissingFieldError("missing DbtrAcct/Id")
    creditor = _account(_path(transfer, "CdtrAcct"))
    if not creditor:
        raise Iso20022MissingFieldError("missing CdtrAcct/Id")

    remittance = _child(transfer, "RmtInf")
    parts: list[str] = []
    if remittance is not None:
        for item in list(remittance):
            if _local(item.tag) == "Ustrd":
                value = _text(item)
                if value:
                    parts.append(value)
    memo = " ".join(parts).strip()[:MAX_MEMO_CHARS]

    message_id = _text(_path(message, "GrpHdr", "MsgId")) or None
    return ParsedPayment(
        amount=amount,
        currency=currency,
        debtor_account=debtor[:MAX_ACCOUNT_CHARS],
        creditor_account=creditor[:MAX_ACCOUNT_CHARS],
        memo=memo,
        message_id=message_id,
    )


def to_transaction_payload(parsed: ParsedPayment, *, step: int = 1) -> dict[str, object]:
    """Map a parsed payment onto the gateway transaction schema."""
    amount = float(parsed.amount)
    return {
        "step": int(step),
        "type": "TRANSFER",
        "amount": amount,
        "nameOrig": parsed.debtor_account,
        "oldbalanceOrg": amount,
        "newbalanceOrig": 0.0,
        "nameDest": parsed.creditor_account,
        "oldbalanceDest": 0.0,
        "newbalanceDest": amount,
        "memo": parsed.memo or None,
    }
