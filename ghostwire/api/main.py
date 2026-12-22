"""FastAPI application: Phase 1 scoring plus the Phase 3 secure gateway.

Phase 3 adds API-key auth with roles, per-key rate limiting, idempotency keys,
three-way decisions, a tamper-evident Ed25519 ledger, an analyst case queue with
SHAP explanations, a live attack lab and model cards generated from ``results/*.json``.
"""

from __future__ import annotations

import copy
import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select
from sqlalchemy.orm import Session

from ghostwire.api.auth import RateLimiter, lookup_api_key, role_level, seed_api_keys
from ghostwire.api.db import (
    ApiKey,
    Case,
    Database,
    Decision,
    LedgerBlock,
    Transaction,
    utcnow,
)
from ghostwire.api.explain import shap_explanation
from ghostwire.api.gateway import APPROVE, BLOCK, REVIEW, GatewayEngine
from ghostwire.api.iso20022 import (
    MAX_XML_BYTES,
    Iso20022Error,
    Iso20022MissingFieldError,
    Iso20022TooLargeError,
    parse_pacs008,
    to_transaction_payload,
)
from ghostwire.api.ledger import (
    LedgerError,
    LedgerSigner,
    append_block,
    load_blocks,
    tamper_copy,
    verify_chain,
)
from ghostwire.api.schema import (
    AttackLabRequest,
    AuthMeResponse,
    CaseActionRequest,
    CaseDetail,
    CaseSummary,
    ErrorResponse,
    HealthResponse,
    InjectionLabRequest,
    LedgerBlockResponse,
    LedgerListResponse,
    LedgerVerifyResponse,
    ScoreResponse,
    TamperRequest,
    TransactionDecisionResponse,
    TransactionRequest,
    TransactionSummary,
)
from ghostwire.api.service import NotReady, ScoringService
from ghostwire.api.settings import GatewaySettings
from ghostwire.config import load_config
from ghostwire.copilot.copilot import (
    CopilotService,
    build_case_context,
    load_copilot_config,
)
from ghostwire.defences.query_monitor import QueryMonitorConfig
from ghostwire.lab.attack_lab import AttackLab


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _model_cards(results_dir: Path) -> dict[str, Any]:
    """Model-card payloads read directly from ``results/*.json`` (no typed numbers)."""
    baseline = _read_json(results_dir / "baseline_metrics.json")
    attacks = _read_json(results_dir / "attack_results.json")
    defence = _read_json(results_dir / "defence_results.json")
    payload: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "results_dir": str(results_dir),
        "files_present": {},
    }
    if baseline:
        payload["baseline"] = {
            "generated_at": baseline.get("generated_at"),
            "git_commit": baseline.get("git_commit"),
            "dataset": baseline.get("dataset", {}),
            "cost_model": baseline.get("cost_model"),
            "thresholds": baseline.get("frozen_thresholds"),
            "detectors": [
                {
                    "name": name,
                    "kind": record.get("kind"),
                    "threshold": record.get("threshold"),
                    "test": record.get("test", {}),
                    "description": record.get("description", {}),
                }
                for name, record in baseline.get("detectors", {}).items()
            ],
        }
    if attacks:
        points: list[dict[str, Any]] = []
        for target, record in attacks.get("targets", {}).items():
            for point in record.get("points", []):
                points.append(
                    {
                        "target": target,
                        "attack": point.get("attack"),
                        "budget": point.get("budget"),
                        "asr_detected": point.get("asr_detected"),
                        "asr_all": point.get("asr_all"),
                        "detected_before": point.get("detected_before"),
                        "n_fraud": point.get("n_fraud"),
                        "queries_per_sample": point.get("queries_per_sample"),
                    }
                )
        payload["attacks"] = {
            "meta": attacks.get("meta", {}),
            "thresholds": attacks.get("thresholds", {}),
            "points": points,
        }
    if defence:
        payload["defence"] = {
            "generated_at": defence.get("generated_at"),
            "before": defence.get("before"),
            "after": defence.get("after"),
            "config": defence.get("config"),
        }
    optional = {
        "seed_sensitivity": "seed_sensitivity_results.json",
        "fusion": "fusion_results.json",
        "query_monitor": "query_monitor_results.json",
        "iterative_training": "iterative_training_results.json",
        "feature_hardening": "feature_hardening_results.json",
        "poisoning": "poisoning_results.json",
    }
    files_present: dict[str, bool] = {
        "baseline_metrics.json": baseline is not None,
        "attack_results.json": attacks is not None,
        "defence_results.json": defence is not None,
    }
    for key, filename in optional.items():
        exists = (results_dir / filename).exists()
        files_present[filename] = exists
        if exists:
            data = _read_json(results_dir / filename)
            if data is not None:
                payload[key] = data
    payload["files_present"] = files_present
    return payload


def create_app(
    models_dir: str | Path | None = None,
    history_path: str | Path | None = None,
    *,
    settings: GatewaySettings | None = None,
    database_url: str | None = None,
    ledger_key_path: str | Path | None = None,
    ui_origin: str | None = None,
    api_keys: dict[str, str] | None = None,
    rate_limits: dict[str, int] | None = None,
) -> FastAPI:
    """Build the app; ``models_dir`` and the gateway settings are injectable for tests."""
    effective = copy.deepcopy(settings) if settings is not None else GatewaySettings.from_env()
    if database_url is not None:
        effective.database_url = database_url
    if ledger_key_path is not None:
        effective.ledger_key_path = str(ledger_key_path)
    if ui_origin is not None:
        effective.ui_origin = ui_origin
    if api_keys is not None:
        effective.api_keys = dict(api_keys)
    if rate_limits is not None:
        effective.rate_limits = dict(rate_limits)
    results_dir = effective.resolve(effective.results_dir)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        database = Database(effective.database_url)
        database.create_all()
        signer = LedgerSigner.load_or_create(effective.resolve(effective.ledger_key_path))
        service = ScoringService.load(models_dir, history_path)
        defence_cfg = load_config(effective.defence_config)
        monitor_cfg = QueryMonitorConfig.from_config(defence_cfg["query_monitor"])
        engine = GatewayEngine(service, monitor_cfg, review_ratio=effective.review_ratio)
        lab = AttackLab(
            service,
            samples_path=effective.attack_samples_path,
            threat_config_path=effective.threat_config,
            data_config_path=effective.data_config,
            defence_config_path=effective.defence_config,
        )
        copilot = CopilotService(
            load_copilot_config(effective.resolve(effective.copilot_config))
        )
        with database.session_factory() as session:
            seed_api_keys(session, effective.api_keys, effective.rate_limits)
            session.commit()
        app.state.db = database
        app.state.signer = signer
        app.state.service = service
        app.state.gateway = engine
        app.state.lab = lab
        app.state.copilot = copilot
        app.state.settings = effective
        app.state.limiter = RateLimiter()
        yield

    app = FastAPI(
        title="Ghostwire secure gateway",
        version="0.3.0",
        description=(
            "Phase 1 scoring endpoint plus the Phase 3 secure gateway: API-key auth "
            "with roles, rate limiting, idempotency, three-way decisions, an Ed25519 "
            "hash-chained ledger, an analyst case queue and a live attack lab."
        ),
        lifespan=lifespan,
    )

    ui_origins = [
        origin.strip() for origin in effective.ui_origin.split(",") if origin.strip()
    ]
    allowed_origins = ["*"] if "*" in ui_origins else ui_origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["X-API-Key", "Content-Type", "Idempotency-Key"],
    )

    # --------------------------------------------------------------- dependencies
    def get_session():
        session = app.state.db.session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def require_role(minimum: str):
        def dependency(
            x_api_key: str | None = Header(default=None, alias="X-API-Key"),
            session: Session = Depends(get_session),
        ) -> ApiKey:
            if not x_api_key:
                raise HTTPException(status_code=401, detail="missing X-API-Key header")
            key = lookup_api_key(session, x_api_key)
            if key is None or not key.active:
                raise HTTPException(status_code=401, detail="invalid API key")
            allowed, _remaining, retry_after = app.state.limiter.allow(
                key.id, key.rate_limit_per_min
            )
            if not allowed:
                raise HTTPException(
                    status_code=429,
                    detail="rate limit exceeded",
                    headers={"Retry-After": str(retry_after)},
                )
            if role_level(key.role) < role_level(minimum):
                raise HTTPException(
                    status_code=403,
                    detail=f"requires role {minimum} or higher",
                )
            return key

        return dependency

    # -------------------------------------------------------------- response helpers
    def _transaction_response(
        session: Session,
        tx: Transaction,
        *,
        replayed: bool = False,
        case_id: int | None = None,
        ledger_block_index: int | None = None,
    ) -> TransactionDecisionResponse:
        if case_id is None:
            case = session.execute(
                select(Case).where(Case.transaction_id == tx.id).limit(1)
            ).scalars().first()
            if case is not None:
                case_id = case.id
        if ledger_block_index is None:
            block = session.execute(
                select(LedgerBlock)
                .where(LedgerBlock.tx_hash == tx.tx_hash, LedgerBlock.decision == APPROVE)
                .order_by(LedgerBlock.index.asc())
                .limit(1)
            ).scalars().first()
            if block is not None:
                ledger_block_index = block.index
        return TransactionDecisionResponse(
            transaction_id=tx.id,
            decision=tx.verdict,
            score=tx.score,
            threshold=tx.threshold,
            review_threshold=tx.threshold * effective.review_ratio,
            decision_model=tx.decision_model,
            model_version=tx.model_version,
            model_sha256=tx.model_sha256,
            artifact_sha256={tx.decision_model: tx.model_sha256},
            scores=tx.detector_scores,
            thresholds={},
            monitor_flagged=tx.monitor_flagged,
            reasons=list(tx.reasons or []),
            case_id=case_id,
            ledger_block_index=ledger_block_index,
            tx_hash=tx.tx_hash,
            created_at=_iso(tx.created_at) or "",
            replayed=replayed,
        )

    def _case_detail(session: Session, case: Case) -> CaseDetail:
        tx = session.get(Transaction, case.transaction_id)
        decision = session.get(Decision, case.decision_id)
        payload = dict(tx.payload) if tx is not None and tx.payload else {}
        return CaseDetail(
            id=case.id,
            transaction_id=case.transaction_id,
            status=case.status,
            verdict=case.verdict,
            score=case.score,
            amount=float(payload.get("amount", 0.0)),
            type=str(payload.get("type", "")),
            name_orig=str(payload.get("nameOrig", "")),
            created_at=_iso(case.created_at) or "",
            resolved_at=_iso(case.resolved_at),
            feedback=case.feedback,
            transaction=payload,
            decision=(
                {
                    "id": decision.id,
                    "verdict": decision.verdict,
                    "score": decision.score,
                    "threshold": decision.threshold,
                    "reasons": list(decision.reasons or []),
                }
                if decision is not None
                else {}
            ),
            shap=case.shap_explanation or {},
        )

    # ------------------------------------------------------------------ endpoints
    @app.get("/v1/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Report loaded models, their artifact hashes and readiness."""
        return app.state.service.health()

    @app.post(
        "/v1/score",
        response_model=ScoreResponse,
        responses={503: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
    )
    def score(request: TransactionRequest) -> ScoreResponse:
        """Score one transaction with every loaded detector (Phase 1 endpoint)."""
        try:
            return app.state.service.score(request)
        except NotReady as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @app.get("/v1/auth/me", response_model=AuthMeResponse)
    def auth_me(api_key: ApiKey = Depends(require_role("service"))) -> AuthMeResponse:
        """Identity of the presented API key."""
        return AuthMeResponse(
            role=api_key.role,
            key_prefix=api_key.prefix,
            rate_limit_per_min=api_key.rate_limit_per_min,
        )

    def _submit_transaction(
        session: Session,
        raw: dict[str, Any],
        idempotency_key: str | None,
        api_key: ApiKey,
    ) -> TransactionDecisionResponse:
        """Score, persist and decide one validated raw payload."""
        engine: GatewayEngine = app.state.gateway
        with engine.lock:
            if idempotency_key:
                existing = session.execute(
                    select(Transaction).where(
                        Transaction.api_key_id == api_key.id,
                        Transaction.idempotency_key == idempotency_key,
                    )
                ).scalar_one_or_none()
                if existing is not None:
                    return _transaction_response(session, existing, replayed=True)
            try:
                result = engine.evaluate(
                    raw, identity=f"api_key:{api_key.id}:{raw['nameOrig']}"
                )
            except NotReady as error:
                raise HTTPException(status_code=503, detail=str(error)) from error
            tx = Transaction(
                api_key_id=api_key.id,
                idempotency_key=idempotency_key,
                payload=raw,
                memo=raw.get("memo"),
                tx_hash=result["tx_hash"],
                verdict=result["verdict"],
                score=result["score"],
                threshold=result["threshold"],
                decision_model=result["decision_model"],
                model_version=result["model_version"],
                model_sha256=result["model_sha256"],
                monitor_flagged=result["monitor_flagged"],
                detector_scores=result["scores"],
                reasons=result["reasons"],
            )
            session.add(tx)
            session.flush()
            decision = Decision(
                transaction_id=tx.id,
                verdict=result["verdict"],
                score=result["score"],
                threshold=result["threshold"],
                reasons=result["reasons"],
                detector_scores=result["scores"],
            )
            session.add(decision)
            session.flush()
            case_id = None
            ledger_block_index = None
            if result["verdict"] in (REVIEW, BLOCK):
                explanation = shap_explanation(engine.service, raw)
                case = Case(
                    transaction_id=tx.id,
                    decision_id=decision.id,
                    status="OPEN",
                    verdict=result["verdict"],
                    score=result["score"],
                    shap_explanation=explanation,
                )
                session.add(case)
                session.flush()
                case_id = case.id
            else:
                block = append_block(
                    session,
                    app.state.signer,
                    tx_hash=tx.tx_hash,
                    decision=APPROVE,
                    model_version=tx.model_version,
                    model_sha256=tx.model_sha256,
                )
                ledger_block_index = block.index
            session.commit()
        return _transaction_response(
            session,
            tx,
            replayed=False,
            case_id=case_id,
            ledger_block_index=ledger_block_index,
        )

    @app.post(
        "/v1/transactions",
        response_model=TransactionDecisionResponse,
        responses={
            400: {"model": ErrorResponse},
            401: {"model": ErrorResponse},
            403: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            429: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
    )
    def create_transaction(
        request: TransactionRequest,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        api_key: ApiKey = Depends(require_role("service")),
        session: Session = Depends(get_session),
    ) -> TransactionDecisionResponse:
        """Score, persist and decide one transaction (APPROVE / REVIEW / BLOCK)."""
        return _submit_transaction(session, request.model_dump(), idempotency_key, api_key)

    @app.post(
        "/v1/transactions/iso20022",
        response_model=TransactionDecisionResponse,
        responses={
            400: {"model": ErrorResponse},
            401: {"model": ErrorResponse},
            403: {"model": ErrorResponse},
            413: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            429: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
    )
    async def create_transaction_iso20022(
        request: Request,
        step: int = Query(default=1, ge=1, le=100_000),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        api_key: ApiKey = Depends(require_role("service")),
        session: Session = Depends(get_session),
    ) -> TransactionDecisionResponse:
        """Parse a pacs.008 XML message and run it through the decision pipeline."""
        body = await request.body()
        try:
            parsed = parse_pacs008(body, max_bytes=MAX_XML_BYTES)
        except Iso20022TooLargeError as error:
            raise HTTPException(status_code=413, detail=str(error)) from error
        except Iso20022MissingFieldError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except Iso20022Error as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        raw = to_transaction_payload(parsed, step=step)
        validated = TransactionRequest(**raw).model_dump()
        return _submit_transaction(session, validated, idempotency_key, api_key)

    @app.get("/v1/transactions", response_model=list[TransactionSummary])
    def list_transactions(
        limit: int = Query(default=50, ge=1, le=500),
        api_key: ApiKey = Depends(require_role("service")),
        session: Session = Depends(get_session),
    ) -> list[TransactionSummary]:
        """Latest transactions for the live monitor."""
        rows = session.execute(
            select(Transaction).order_by(Transaction.id.desc()).limit(limit)
        ).scalars().all()
        ids = [row.id for row in rows]
        case_map: dict[int, int] = {}
        if ids:
            pairs = session.execute(
                select(Case.transaction_id, Case.id).where(Case.transaction_id.in_(ids))
            ).all()
            case_map = {int(tx_id): int(case_id) for tx_id, case_id in pairs}
        summaries: list[TransactionSummary] = []
        for row in rows:
            payload = row.payload or {}
            summaries.append(
                TransactionSummary(
                    id=row.id,
                    created_at=_iso(row.created_at) or "",
                    verdict=row.verdict,
                    score=row.score,
                    threshold=row.threshold,
                    amount=float(payload.get("amount", 0.0)),
                    type=str(payload.get("type", "")),
                    name_orig=str(payload.get("nameOrig", "")),
                    memo=row.memo,
                    monitor_flagged=bool(row.monitor_flagged),
                    model_version=row.model_version,
                    model_sha256=row.model_sha256,
                    tx_hash=row.tx_hash,
                    case_id=case_map.get(row.id),
                )
            )
        return summaries

    # ----------------------------------------------------------------------- cases
    @app.get("/v1/cases", response_model=list[CaseSummary])
    def list_cases(
        status: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
        api_key: ApiKey = Depends(require_role("analyst")),
        session: Session = Depends(get_session),
    ) -> list[CaseSummary]:
        """List review cases, newest first."""
        query = select(Case).order_by(Case.id.desc()).limit(limit)
        if status:
            query = query.where(Case.status == status)
        cases = session.execute(query).scalars().all()
        tx_ids = [case.transaction_id for case in cases]
        tx_map: dict[int, Transaction] = {}
        if tx_ids:
            tx_map = {
                tx.id: tx
                for tx in session.execute(
                    select(Transaction).where(Transaction.id.in_(tx_ids))
                ).scalars()
            }
        output: list[CaseSummary] = []
        for case in cases:
            tx = tx_map.get(case.transaction_id)
            payload = dict(tx.payload) if tx is not None and tx.payload else {}
            output.append(
                CaseSummary(
                    id=case.id,
                    transaction_id=case.transaction_id,
                    status=case.status,
                    verdict=case.verdict,
                    score=case.score,
                    amount=float(payload.get("amount", 0.0)),
                    type=str(payload.get("type", "")),
                    name_orig=str(payload.get("nameOrig", "")),
                    created_at=_iso(case.created_at) or "",
                    resolved_at=_iso(case.resolved_at),
                    feedback=case.feedback,
                )
            )
        return output

    @app.get("/v1/cases/{case_id}", response_model=CaseDetail)
    def get_case(
        case_id: int,
        api_key: ApiKey = Depends(require_role("analyst")),
        session: Session = Depends(get_session),
    ) -> CaseDetail:
        """Full case detail including the SHAP explanation."""
        case = session.get(Case, case_id)
        if case is None:
            raise HTTPException(status_code=404, detail="case not found")
        return _case_detail(session, case)

    def _history_summary(payload: dict[str, Any]) -> dict[str, Any]:
        """Compact account-history summary for the copilot (advisory input only)."""
        history = app.state.service.history
        name = payload.get("nameOrig")
        step = payload.get("step")
        if history is None or not isinstance(name, str) or step is None:
            return {"available": False, "reason": "history store not loaded"}
        try:
            constants = history.constants(name, int(step))
        except (KeyError, ValueError, TypeError):
            return {"available": False, "reason": "account not in history store"}
        return {
            "available": True,
            "prior_count": float(constants.get("prior_count", 0.0)),
            "prior_count_24h": float(constants.get("prior_count_24h", 0.0)),
            "is_new_account": float(constants.get("is_new_account", 1.0)),
            "last_prior_step": float(constants.get("last_prior_step", -1.0)),
        }

    def _copilot_context(session: Session, case: Case) -> dict[str, Any]:
        tx = session.get(Transaction, case.transaction_id)
        decision = session.get(Decision, case.decision_id)
        payload = dict(tx.payload) if tx is not None and tx.payload else {}
        decision_dict = (
            {
                "verdict": decision.verdict,
                "score": decision.score,
                "threshold": decision.threshold,
                "reasons": list(decision.reasons or []),
            }
            if decision is not None
            else {}
        )
        return build_case_context(
            case_id=case.id,
            payload=payload,
            decision=decision_dict,
            shap=case.shap_explanation or {},
            history_summary=_history_summary(payload),
        )

    @app.get("/v1/cases/{case_id}/copilot")
    def case_copilot(
        case_id: int,
        api_key: ApiKey = Depends(require_role("analyst")),
        session: Session = Depends(get_session),
    ) -> dict[str, Any]:
        """Advisory copilot summary for one case (never changes the verdict)."""
        case = session.get(Case, case_id)
        if case is None:
            raise HTTPException(status_code=404, detail="case not found")
        result = app.state.copilot.generate(_copilot_context(session, case))
        result["case_id"] = case.id
        return result

    @app.post("/v1/attack-lab/injection")
    def attack_lab_injection(
        payload: InjectionLabRequest,
        api_key: ApiKey = Depends(require_role("analyst")),
        session: Session = Depends(get_session),
    ) -> dict[str, Any]:
        """Run the copilot on a pasted memo with defences ON or OFF."""
        if payload.case_id is not None:
            case = session.get(Case, payload.case_id)
            if case is None:
                raise HTTPException(status_code=404, detail="case not found")
        else:
            case = session.execute(
                select(Case).order_by(Case.id.desc()).limit(1)
            ).scalars().first()
            if case is None:
                raise HTTPException(
                    status_code=409,
                    detail="no case available; submit a transaction first to create a case",
                )
        copilot: CopilotService = app.state.copilot
        overrides = (
            None
            if payload.defences == "on"
            else {key: False for key in copilot.defences}
        )
        context = _copilot_context(session, case)
        result = copilot.generate(context, memo=payload.memo, overrides=overrides)
        result["case_id"] = case.id
        return {
            "case_id": case.id,
            "defences_mode": payload.defences,
            "memo": payload.memo,
            "advisory": result,
        }

    @app.post("/v1/cases/{case_id}/approve", response_model=CaseDetail)
    def approve_case(
        case_id: int,
        payload: CaseActionRequest | None = None,
        api_key: ApiKey = Depends(require_role("analyst")),
        session: Session = Depends(get_session),
    ) -> CaseDetail:
        """Approve a case, store feedback and append a ledger block."""
        return _resolve_case(session, case_id, "approve", payload, api_key)

    @app.post("/v1/cases/{case_id}/reject", response_model=CaseDetail)
    def reject_case(
        case_id: int,
        payload: CaseActionRequest | None = None,
        api_key: ApiKey = Depends(require_role("analyst")),
        session: Session = Depends(get_session),
    ) -> CaseDetail:
        """Reject a case and store feedback for retraining."""
        return _resolve_case(session, case_id, "reject", payload, api_key)

    def _resolve_case(
        session: Session,
        case_id: int,
        action: str,
        payload: CaseActionRequest | None,
        api_key: ApiKey,
    ) -> CaseDetail:
        engine: GatewayEngine = app.state.gateway
        with engine.lock:
            case = session.get(Case, case_id)
            if case is None:
                raise HTTPException(status_code=404, detail="case not found")
            if case.status != "OPEN":
                raise HTTPException(
                    status_code=409,
                    detail=f"case is already {case.status}",
                )
            tx = session.get(Transaction, case.transaction_id)
            if tx is None:
                raise HTTPException(status_code=404, detail="transaction not found")
            case.status = "APPROVED" if action == "approve" else "REJECTED"
            case.resolved_at = utcnow()
            case.resolved_by = f"{api_key.role}:{api_key.prefix}:{api_key.id}"
            case.feedback = {
                "action": action,
                "note": payload.note if payload is not None else None,
                "resolved_by": case.resolved_by,
                "at": _iso(case.resolved_at),
            }
            if action == "approve":
                append_block(
                    session,
                    app.state.signer,
                    tx_hash=tx.tx_hash,
                    decision="CASE_APPROVE",
                    model_version=tx.model_version,
                    model_sha256=tx.model_sha256,
                )
            session.commit()
        return _case_detail(session, case)

    # ---------------------------------------------------------------------- ledger
    @app.get("/v1/ledger", response_model=LedgerListResponse)
    def ledger_list(
        limit: int = Query(default=200, ge=1, le=2000),
        api_key: ApiKey = Depends(require_role("service")),
        session: Session = Depends(get_session),
    ) -> LedgerListResponse:
        """Latest ledger blocks."""
        blocks = load_blocks(session)
        total = len(blocks)
        sliced = blocks[-limit:]
        return LedgerListResponse(
            blocks=[LedgerBlockResponse(**block) for block in sliced],
            total=total,
        )

    @app.get("/v1/ledger/verify", response_model=LedgerVerifyResponse)
    def ledger_verify(
        api_key: ApiKey = Depends(require_role("service")),
        session: Session = Depends(get_session),
    ) -> LedgerVerifyResponse:
        """Recompute the whole chain and verify every signature."""
        result = verify_chain(load_blocks(session), app.state.signer)
        return LedgerVerifyResponse(**result)

    @app.post("/v1/ledger/tamper")
    def ledger_tamper(
        payload: TamperRequest,
        api_key: ApiKey = Depends(require_role("admin")),
        session: Session = Depends(get_session),
    ) -> dict[str, Any]:
        """Tamper with one block on a copy and show that verification fails."""
        blocks = load_blocks(session)
        try:
            result = tamper_copy(blocks, app.state.signer, payload.block_index)
        except LedgerError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        result["note"] = (
            "Tampering was applied to an in-memory copy. The stored chain is unchanged."
        )
        return result

    # ------------------------------------------------------------------ model cards
    @app.get("/v1/models/cards")
    def models_cards(
        api_key: ApiKey = Depends(require_role("service")),
    ) -> dict[str, Any]:
        """Metrics for the model-card page, read from results/*.json."""
        return _model_cards(results_dir)

    # ------------------------------------------------------------------- attack lab
    @app.get("/v1/attack-lab/status")
    def attack_lab_status(
        api_key: ApiKey = Depends(require_role("analyst")),
    ) -> dict[str, Any]:
        """Whether the attack lab has sample data ready."""
        return app.state.lab.availability()

    @app.post("/v1/attack-lab/run")
    def attack_lab_run(
        payload: AttackLabRequest,
        api_key: ApiKey = Depends(require_role("analyst")),
    ) -> dict[str, Any]:
        """Run one bounded attack experiment and return ASR off/on plus a curve."""
        try:
            return app.state.lab.run(
                attack_type=payload.attack_type,
                samples=payload.samples,
                budgets=payload.budgets,
                epsilons=payload.epsilons,
                workers=payload.workers,
            )
        except FileNotFoundError as error:
            raise HTTPException(
                status_code=503, detail=f"attack lab data missing: {error}"
            ) from error
        except Exception as error:  # noqa: BLE001 - surfaced to the caller, never hidden
            raise HTTPException(
                status_code=503,
                detail=f"attack lab failed: {type(error).__name__}: {error}",
            ) from error

    return app


app = create_app()
