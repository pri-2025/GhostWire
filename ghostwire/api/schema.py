"""HTTP schemas.

The transaction request body contains **only** fields a payment switch actually has.
There is no field for an attack flag, an evaluation label, a frozen threshold or a
model name: ``extra="forbid"`` makes such a request a 422.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

TransactionType = Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
Verdict = Literal["APPROVE", "REVIEW", "BLOCK"]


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
    memo: str | None = Field(
        default=None,
        max_length=140,
        description="Free-text remittance info (ISO 20022 RmtInf/Ustrd). Never a detector feature.",
    )


class ScoreResponse(BaseModel):
    """Detector output for one transaction (Phase 1 endpoint)."""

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


# ----------------------------------------------------------------- Phase 3 gateway


class TransactionDecisionResponse(BaseModel):
    """Gateway decision for one transaction."""

    transaction_id: int
    decision: Verdict
    score: float
    threshold: float
    review_threshold: float
    decision_model: str
    model_version: str
    model_sha256: str
    artifact_sha256: dict[str, str]
    scores: dict[str, float]
    thresholds: dict[str, float]
    monitor_flagged: bool
    reasons: list[str]
    case_id: int | None = None
    ledger_block_index: int | None = None
    tx_hash: str
    created_at: str
    replayed: bool = False


class TransactionSummary(BaseModel):
    """Compact transaction row for the live monitor."""

    id: int
    created_at: str
    verdict: str
    score: float
    threshold: float
    amount: float
    type: str
    name_orig: str
    memo: str | None = None
    monitor_flagged: bool
    model_version: str
    model_sha256: str
    tx_hash: str
    case_id: int | None = None


class CaseSummary(BaseModel):
    """Analyst case list row."""

    id: int
    transaction_id: int
    status: str
    verdict: str
    score: float
    amount: float
    type: str
    name_orig: str
    created_at: str
    resolved_at: str | None = None
    feedback: dict[str, Any] | None = None


class CaseDetail(CaseSummary):
    """Full case view with SHAP explanation and stored feedback."""

    transaction: dict[str, Any]
    decision: dict[str, Any]
    shap: dict[str, Any]
    ledger_block_index: int | None = None


class CaseActionRequest(BaseModel):
    """Analyst approve/reject body."""

    model_config = ConfigDict(extra="forbid")
    note: str | None = Field(default=None, max_length=2000)


class LedgerBlockResponse(BaseModel):
    """One ledger block."""

    id: int
    index: int
    tx_hash: str
    decision: str
    model_version: str
    model_sha256: str
    timestamp: str
    prev_hash: str
    block_hash: str
    signature: str


class LedgerListResponse(BaseModel):
    """Ledger block list (latest ``limit`` blocks, plus total)."""

    blocks: list[LedgerBlockResponse]
    total: int


class LedgerVerifyResponse(BaseModel):
    """Chain verification result."""

    valid: bool
    blocks_checked: int
    blocks_total: int
    first_broken: dict[str, Any] | None = None
    head_hash: str | None = None
    public_key_hex: str | None = None


class TamperRequest(BaseModel):
    """Tamper-demo request (applied to an in-memory copy only)."""

    model_config = ConfigDict(extra="forbid")
    block_index: int | None = Field(default=None, ge=1)


class AttackLabRequest(BaseModel):
    """Live attack lab parameters."""

    model_config = ConfigDict(extra="forbid")
    attack_type: Literal["pgd", "hsj"] = "pgd"
    samples: int = Field(default=6, ge=1, le=100)
    budgets: list[int] = Field(default_factory=lambda: [5, 10])
    epsilons: list[float] = Field(default_factory=lambda: [0.1, 0.2, 0.35])
    workers: int = Field(default=4, ge=1, le=8)


class InjectionLabRequest(BaseModel):
    """Attack-lab prompt-injection request: one memo, defences on or off."""

    model_config = ConfigDict(extra="forbid")
    memo: str = Field(..., min_length=1, max_length=4000)
    defences: Literal["on", "off"] = "on"
    case_id: int | None = Field(default=None, ge=1)


class AuthMeResponse(BaseModel):
    """Identity of the presented API key."""

    role: str
    key_prefix: str
    rate_limit_per_min: int
