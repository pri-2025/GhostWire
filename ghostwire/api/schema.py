"""HTTP schemas.

The request body contains **only** fields a payment switch actually has. There is
no field for an attack flag, an evaluation label, a frozen threshold or a model
name: ``extra="forbid"`` makes such a request a 422.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

TransactionType = Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]


class TransactionRequest(BaseModel):
    """One payment transaction, exactly as the switch would send it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    step: int = Field(..., ge=1, le=100_000, description="Hours since stream start.")
    type: TransactionType = Field(..., description="PaySim transaction type.")
    amount: float = Field(..., ge=0.0, le=1e12, description="Transaction amount.")
    nameOrig: str = Field(..., min_length=1, max_length=64)
    oldbalanceOrg: float = Field(..., ge=0.0, le=1e13)
    newbalanceOrig: float = Field(..., ge=0.0, le=1e13)
    nameDest: str = Field(..., min_length=1, max_length=64)
    oldbalanceDest: float = Field(..., ge=0.0, le=1e13)
    newbalanceDest: float = Field(..., ge=0.0, le=1e13)


class ScoreResponse(BaseModel):
    """Detector output for one transaction."""

    verdict: Literal["fraud", "legit"]
    score: float = Field(..., description="Score of the decision model.")
    threshold: float = Field(..., description="Frozen threshold used for the verdict.")
    decision_model: str
    scores: dict[str, float]
    thresholds: dict[str, float]
    detected_by: list[str]
    model_version: str
    artifact_sha256: dict[str, str]
    history_available: bool


class ModelHealth(BaseModel):
    """One loaded detector."""

    kind: str
    version: str
    artifact_sha256: str
    artifact_verified: bool


class HealthResponse(BaseModel):
    """Service readiness and model provenance."""

    status: Literal["ok", "degraded"]
    models: dict[str, ModelHealth]
    thresholds_loaded: bool
    history_loaded: bool
    git_commit: str | None = None


class ErrorResponse(BaseModel):
    """Error body."""

    detail: str
