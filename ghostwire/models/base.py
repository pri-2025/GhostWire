"""Common detector interface.

All detectors expose ``score(X)`` oriented so that **higher means more fraud-like**
and ``predict(X)`` for the binary verdict at a frozen threshold. Supervised models
also expose ``predict_proba``; anomaly detectors map their raw score into ``[0, 1]``
through a monotone calibration fitted on legitimate validation traffic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class Detector(ABC):
    """Abstract detector over the engineered feature matrix."""

    name: str = "detector"
    kind: str = "supervised"  # "supervised" | "anomaly"

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> Detector:
        """Train on features ``X`` and labels ``y``.

        Anomaly detectors receive the full training set and select the legitimate
        rows themselves; this keeps the label out of the detection path at scoring
        time and makes the training contract identical across detectors.
        """

    @abstractmethod
    def score(self, X: np.ndarray) -> np.ndarray:
        """Fraud-likeness score, higher is more suspicious."""

    @abstractmethod
    def save(self, directory: Any) -> str:
        """Persist the artifact and return its filename inside ``directory``."""

    @classmethod
    @abstractmethod
    def load(cls, directory: Any, filename: str) -> Detector:
        """Restore an artifact."""

    @property
    def supports_gradients(self) -> bool:
        """True if the model is a differentiable torch module."""
        return False

    def predict(self, X: np.ndarray, threshold: float) -> np.ndarray:
        """Binary verdict at ``threshold``."""
        return (self.score(X) >= threshold).astype(np.int8)

    def as_dict(self) -> dict[str, Any]:
        """Small serialisable description for manifests and the API."""
        return {"name": self.name, "kind": self.kind}


class ThresholdBundle:
    """Frozen decision thresholds selected on validation data only."""

    def __init__(self, thresholds: dict[str, float], metadata: dict[str, Any] | None = None):
        self.thresholds = dict(thresholds)
        self.metadata = metadata or {}

    def __getitem__(self, key: str) -> float:
        return self.thresholds[key]

    def get(self, key: str, default: float | None = None) -> float | None:
        return self.thresholds.get(key, default)

    def to_dict(self) -> dict[str, Any]:
        return {"thresholds": self.thresholds, "metadata": self.metadata}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ThresholdBundle:
        return cls(payload["thresholds"], payload.get("metadata", {}))

    def save(self, path: Any) -> None:
        import json

        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)

    @classmethod
    def load(cls, path: Any) -> ThresholdBundle:
        import json

        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))
