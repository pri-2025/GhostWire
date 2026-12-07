"""Isolation Forest anomaly detector (legitimate-only training)."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest

from ghostwire.models.base import Detector
from ghostwire.models.preprocessing import Standardizer

ARTIFACT = "model.pkl"


class IsolationForestDetector(Detector):
    """Tree-based density anomaly detector, scored as ``-score_samples``."""

    name = "isolation_forest"
    kind = "anomaly"

    def __init__(self, config: dict[str, Any], seed: int = 1337) -> None:
        self.config = dict(config)
        self.seed = seed
        self.model: IsolationForest | None = None
        self.scaler: Standardizer | None = None
        self.calibration: dict[str, float] = {"lo": 0.0, "hi": 1.0}
        self.n_legit_trained = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> IsolationForestDetector:
        """Train on the legitimate rows only."""
        legit = X[y.astype(bool) == False]  # noqa: E712 - explicit for readability
        if legit.shape[0] < 64:
            raise ValueError("not enough legitimate rows to train IsolationForest")
        self.n_legit_trained = int(legit.shape[0])
        self.scaler = Standardizer.fit(X)
        Xs = self.scaler.transform(legit)
        self.model = IsolationForest(
            n_estimators=int(self.config.get("n_estimators", 200)),
            max_samples=self.config.get("max_samples", 0.5),
            contamination=self.config.get("contamination", "auto"),
            random_state=self.seed,
            n_jobs=1,
        )
        self.model.fit(Xs)
        raw = -self.model.score_samples(Xs)
        self.calibration = {
            "lo": float(np.quantile(raw, 0.001)),
            "hi": float(np.quantile(raw, 0.999)),
        }
        return self

    def raw_score(self, X: np.ndarray) -> np.ndarray:
        """Uncalibrated anomaly score (higher == more anomalous)."""
        if self.model is None or self.scaler is None:
            raise RuntimeError("detector is not fitted")
        return -self.model.score_samples(self.scaler.transform(X))

    def score(self, X: np.ndarray) -> np.ndarray:
        """Anomaly score squashed into ``[0, 1]``."""
        raw = self.raw_score(X)
        lo, hi = self.calibration["lo"], self.calibration["hi"]
        return np.clip((raw - lo) / max(hi - lo, 1e-12), 0.0, 1.0)

    def save(self, directory: str | Path) -> str:
        """Pickle the sklearn estimator together with its scaler."""
        if self.model is None or self.scaler is None:
            raise RuntimeError("detector is not fitted")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / ARTIFACT).open("wb") as handle:
            pickle.dump(
                {
                    "model": self.model,
                    "scaler": self.scaler.state(),
                    "calibration": self.calibration,
                    "config": self.config,
                    "seed": self.seed,
                    "n_legit_trained": self.n_legit_trained,
                },
                handle,
                protocol=4,
            )
        return ARTIFACT

    @classmethod
    def load(cls, directory: str | Path, filename: str = ARTIFACT) -> IsolationForestDetector:
        """Restore a pickled detector."""
        with (Path(directory) / filename).open("rb") as handle:
            payload = pickle.load(handle)
        scaler = payload["scaler"]
        detector = cls(payload["config"], seed=payload.get("seed", 1337))
        detector.model = payload["model"]
        detector.scaler = Standardizer(mean=scaler["scaler_mean"], std=scaler["scaler_std"])
        detector.calibration = payload["calibration"]
        detector.n_legit_trained = int(payload.get("n_legit_trained", 0))
        return detector
