"""Shared helpers for the Phase 3 gateway tests."""

from __future__ import annotations

from typing import Any

from ghostwire.api.main import create_app
from ghostwire.api.settings import GatewaySettings

RAW_FIELDS: tuple[str, ...] = (
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
)
SERVICE_KEY = "svc-key-test"
ANALYST_KEY = "ana-key-test"
ADMIN_KEY = "adm-key-test"


def headers(key: str, idempotency: str | None = None) -> dict[str, str]:
    """Request headers with an API key and optional idempotency key."""
    values = {"X-API-Key": key}
    if idempotency is not None:
        values["Idempotency-Key"] = idempotency
    return values


def payload(row: Any) -> dict[str, Any]:
    """Raw transaction body for one dataframe row."""
    return {
        field: (row[field].item() if hasattr(row[field], "item") else row[field])
        for field in RAW_FIELDS
    }


def make_app(tiny_store: tuple[Any, Any], tmp_path: Any, rate_limits: dict[str, int] | None = None):
    """Build an app backed by a temp SQLite DB and a temp Ed25519 key."""
    models_dir, results_dir = tiny_store
    settings = GatewaySettings()
    settings.results_dir = str(results_dir)
    settings.database_url = f"sqlite:///{(tmp_path / 'gateway.db').as_posix()}"
    settings.ledger_key_path = str(tmp_path / "ledger_signing_key.pem")
    settings.ui_origin = "http://localhost:5173"
    settings.api_keys = {
        "service": SERVICE_KEY,
        "analyst": ANALYST_KEY,
        "admin": ADMIN_KEY,
    }
    settings.rate_limits = rate_limits or {"service": 1000, "analyst": 1000, "admin": 1000}
    # Percentile-rank ensemble scores put legitimate tiny-store rows around
    # 0.55-0.6 of the frozen threshold, so use a slightly wider review band
    # (configurable in production via GHOSTWIRE_REVIEW_RATIO) to keep an
    # APPROVE row selectable in tests.
    settings.review_ratio = 0.6
    return create_app(models_dir=models_dir, history_path=None, settings=settings)


def select_payloads(client: Any, prepared: Any) -> dict[str, dict[str, Any]]:
    """Pick one likely-BLOCK fraud row and one likely-APPROVE legit row."""
    test = prepared.raw_split("test")
    fraud_rows = test.loc[test["isFraud"] == 1].sort_values("txn_id").head(40)
    legit_rows = test.loc[test["isFraud"] == 0].sort_values("txn_id").head(300)

    def score_of(body: dict[str, Any]) -> float:
        response = client.post("/v1/score", json=body)
        assert response.status_code == 200, response.text
        return float(response.json()["score"])

    def score_ratio(body: dict[str, Any]) -> float:
        """Score relative to the frozen threshold (lower is more approved)."""
        response = client.post("/v1/score", json=body)
        assert response.status_code == 200, response.text
        info = response.json()
        threshold = float(info["threshold"])
        return float(info["score"]) / threshold if threshold > 0 else float("inf")

    fraud = max((payload(row) for _, row in fraud_rows.iterrows()), key=score_of)
    legit = min((payload(row) for _, row in legit_rows.iterrows()), key=score_ratio)
    return {"fraud": fraud, "legit": legit}
