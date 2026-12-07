"""FastAPI application exposing the frozen detectors."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

from ghostwire.api.schema import (
    ErrorResponse,
    HealthResponse,
    ScoreResponse,
    TransactionRequest,
)
from ghostwire.api.service import NotReady, ScoringService


def create_app(
    models_dir: str | Path | None = None,
    history_path: str | Path | None = None,
) -> FastAPI:
    """Build the app; ``models_dir`` is injectable for tests."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = ScoringService.load(models_dir, history_path)
        yield

    app = FastAPI(
        title="Ghostwire scoring API",
        version="0.1.0",
        description=(
            "Phase 1 scoring endpoint. The request schema has no attack or evaluation "
            "fields: it only accepts fields a payment switch would send."
        ),
        lifespan=lifespan,
    )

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
        """Score one transaction with every loaded detector."""
        try:
            return app.state.service.score(request)
        except NotReady as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    return app


app = create_app()
