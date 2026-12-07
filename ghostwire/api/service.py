"""Model loading and single-transaction scoring.

The service is the only place that turns an HTTP request into a feature vector. It
recomputes the engineered features from the raw fields and the persisted account
history, exactly like the attack layer does, so a transaction scored here and a
transaction scored in the attack harness go through the same code path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ghostwire.api.schema import (
    HealthResponse,
    ModelHealth,
    ScoreResponse,
    TransactionRequest,
)
from ghostwire.features.pipeline import HistoryStore
from ghostwire.features.registry import FEATURE_ORDER
from ghostwire.models.base import Detector, ThresholdBundle
from ghostwire.models.registry import ManifestError, ModelManifest, git_commit
from ghostwire.models.store import MODEL_NAMES, load_thresholds, store_root
from ghostwire.paths import project_path

DECISION_PRIORITY: tuple[str, ...] = ("ensemble", "lgbm", "mlp")


class NotReady(RuntimeError):
    """Raised when the service cannot score (missing models or thresholds)."""


@dataclass
class ScoringService:
    """Loaded detectors + frozen thresholds + optional account history."""

    models_dir: Path
    detectors: dict[str, Detector] = field(default_factory=dict)
    manifests: dict[str, ModelManifest] = field(default_factory=dict)
    thresholds: ThresholdBundle | None = None
    history: HistoryStore | None = None
    load_errors: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(
        cls,
        models_dir: str | Path | None = None,
        history_path: str | Path | None = None,
    ) -> ScoringService:
        """Load every available detector, its manifest and the frozen thresholds."""
        service = cls(models_dir=store_root(models_dir))
        for name in MODEL_NAMES:
            directory = service.models_dir / name
            if not (directory / "manifest.json").exists():
                service.load_errors[name] = "manifest missing"
                continue
            try:
                from ghostwire.models.store import load_detector

                service.manifests[name] = ModelManifest.read(directory)
                service.detectors[name] = load_detector(name, service.models_dir)
            except (ManifestError, OSError, ImportError) as error:
                service.load_errors[name] = f"{type(error).__name__}: {error}"
        try:
            service.thresholds = load_thresholds(service.models_dir)
        except FileNotFoundError:
            service.load_errors["thresholds"] = "run `make eval` to freeze thresholds"
        history_candidate = Path(history_path) if history_path else project_path(
            "data/processed/history_paysim.npz"
        )
        if history_candidate.exists():
            service.history = HistoryStore.load(history_candidate)
        return service

    # ------------------------------------------------------------------ helpers
    @property
    def ready(self) -> bool:
        """True when at least one detector and all its thresholds are available."""
        if not self.detectors or self.thresholds is None:
            return False
        return all(name in self.thresholds.thresholds for name in self.detectors)

    def decision_model(self) -> str:
        """Model used for the verdict (ensemble when loaded)."""
        for name in DECISION_PRIORITY:
            bundle = self.thresholds or ThresholdBundle({})
            if name in self.detectors and name in bundle.thresholds:
                return name
        raise NotReady("no usable decision model")

    def build_features(self, request: TransactionRequest) -> np.ndarray:
        """Engineered feature matrix (1 row) for one request."""
        from ghostwire.features.differentiable import features_from_raw_batch

        raw = request.model_dump()
        if self.history is not None:
            constants = self.history.constants(raw["nameOrig"], int(raw["step"]))
        else:
            constants = {
                "prior_count": 0.0,
                "log_prior_amount_sum": 0.0,
                "log_prior_amount_mean": 0.0,
                "prior_count_24h": 0.0,
                "log_prior_amount_24h": 0.0,
                "last_prior_step": -1.0,
                "is_new_account": 1.0,
            }
        row = features_from_raw_batch([raw], [constants])[0]
        return np.asarray([[row[name] for name in FEATURE_ORDER]], dtype=np.float32)

    def score(self, request: TransactionRequest) -> ScoreResponse:
        """Score one transaction and return the full detector breakdown."""
        if not self.ready:
            raise NotReady(
                "service is not ready: missing models or frozen thresholds; "
                f"details: {self.load_errors}"
            )
        features = self.build_features(request)
        scores = {
            name: float(detector.score(features)[0]) for name, detector in self.detectors.items()
        }
        thresholds = {
            name: float(self.thresholds.thresholds[name])
            for name in self.detectors
            if name in self.thresholds.thresholds
        }
        decision = self.decision_model()
        detected_by = [
            name for name, value in scores.items() if value >= thresholds.get(name, np.inf)
        ]
        return ScoreResponse(
            verdict="fraud" if scores[decision] >= thresholds[decision] else "legit",
            score=scores[decision],
            threshold=thresholds[decision],
            decision_model=decision,
            scores=scores,
            thresholds=thresholds,
            detected_by=detected_by,
            model_version=self.manifests[decision].version,
            artifact_sha256={
                name: manifest.artifact_sha256 for name, manifest in self.manifests.items()
            },
            history_available=self.history is not None,
        )

    def health(self) -> HealthResponse:
        """Readiness + artifact hashes (re-verified on every call)."""
        models: dict[str, ModelHealth] = {}
        for name, detector in self.detectors.items():
            manifest = self.manifests[name]
            verified = True
            try:
                manifest.verify_artifact(self.models_dir)
            except ManifestError:
                verified = False
            models[name] = ModelHealth(
                kind=detector.kind,
                version=manifest.version,
                artifact_sha256=manifest.artifact_sha256,
                artifact_verified=verified,
            )
        all_verified = bool(models) and all(m.artifact_verified for m in models.values())
        return HealthResponse(
            status="ok" if self.ready and all_verified else "degraded",
            models=models,
            thresholds_loaded=self.thresholds is not None,
            history_loaded=self.history is not None,
            git_commit=git_commit(),
        )

    def model_version(self) -> str:
        """Version string of the decision model."""
        return self.manifests[self.decision_model()].version


def service_from_env() -> ScoringService:
    """Load a service from the default project paths."""
    return ScoringService.load()


def describe_scores(payload: dict[str, Any]) -> dict[str, Any]:
    """Small helper for logging without leaking request payloads."""
    return {"verdict": payload.get("verdict"), "score": payload.get("score")}
