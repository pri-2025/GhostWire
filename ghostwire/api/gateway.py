"""Gateway decision engine: query monitor + ensemble verdict with three actions."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ghostwire.api.schema import TransactionRequest
from ghostwire.api.service import NotReady, ScoringService
from ghostwire.defences.query_monitor import QueryMonitor, QueryMonitorConfig
from ghostwire.features.registry import FEATURE_ORDER
from ghostwire.models.preprocessing import Standardizer

APPROVE = "APPROVE"
REVIEW = "REVIEW"
BLOCK = "BLOCK"


def sha256_payload(payload: Any) -> str:
    """Stable SHA-256 of a JSON payload."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class GatewayEngine:
    """Scores transactions, runs the query monitor and maps to APPROVE/REVIEW/BLOCK.

    The review band is ``[review_ratio * threshold, threshold)``. Scores at or above
    the frozen ensemble threshold block the transaction, as does a query-monitor
    probing flag. A single serialising lock guards persistence and chain appends.
    """

    service: ScoringService
    monitor_config: QueryMonitorConfig
    review_ratio: float = 0.5
    monitor: QueryMonitor | None = field(default=None, init=False)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        scaler = getattr(self.service.detectors.get("mlp"), "scaler", None)
        if not isinstance(scaler, Standardizer):
            dim = len(FEATURE_ORDER)
            scaler = Standardizer(mean=np.zeros(dim), std=np.ones(dim))
        self.monitor = QueryMonitor(self.monitor_config, scaler)

    def evaluate(self, raw_payload: dict[str, Any], *, identity: str) -> dict[str, Any]:
        """Score one raw transaction and return the full decision payload."""
        if not self.service.ready:
            raise NotReady(
                "service is not ready: missing models or frozen thresholds; "
                f"details: {self.service.load_errors}"
            )
        request = TransactionRequest(**raw_payload)
        features = self.service.build_features(request)
        assert self.monitor is not None
        monitor_flagged = bool(self.monitor.observe_batch(identity, features)[0])
        scores = {
            name: float(detector.score(features)[0])
            for name, detector in self.service.detectors.items()
        }
        thresholds = {
            name: float(self.service.thresholds.thresholds[name])
            for name in self.service.detectors
            if name in self.service.thresholds.thresholds
        }
        decision_model = self.service.decision_model()
        score = scores[decision_model]
        threshold = thresholds[decision_model]
        review_threshold = threshold * float(self.review_ratio)
        reasons: list[str] = []
        if monitor_flagged:
            verdict = BLOCK
            reasons.append("query_monitor_probing")
        elif score >= threshold:
            verdict = BLOCK
            reasons.append("score_at_or_above_block_threshold")
        elif score >= review_threshold:
            verdict = REVIEW
            reasons.append("score_in_review_band")
        else:
            verdict = APPROVE
            reasons.append("score_below_review_threshold")
        manifest = self.service.manifests[decision_model]
        return {
            "verdict": verdict,
            "score": score,
            "threshold": threshold,
            "review_threshold": review_threshold,
            "decision_model": decision_model,
            "model_version": manifest.version,
            "model_sha256": manifest.artifact_sha256,
            "artifact_sha256": {
                name: item.artifact_sha256 for name, item in self.service.manifests.items()
            },
            "scores": scores,
            "thresholds": thresholds,
            "monitor_flagged": monitor_flagged,
            "reasons": reasons,
            "tx_hash": sha256_payload(raw_payload),
        }
