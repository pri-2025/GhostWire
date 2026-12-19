"""Feature hardening for the LightGBM detector.

Two hardening choices are supported, both applied identically at training and
scoring time so the detector never sees a different feature distribution:

* drop selected attacker-controlled features, and
* winsorise (cap) selected features to a range observed on legitimate training
  traffic, so extreme attacker-chosen values cannot move the score beyond the
  legitimate envelope.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ghostwire.features.registry import FEATURE_ORDER
from ghostwire.models.base import Detector
from ghostwire.models.lgbm import LGBMDetector


class HardenedLGBMDetector(Detector):
    """LightGBM over a hardened view of the engineered feature vector."""

    name = "lgbm"
    kind = "supervised"

    def __init__(
        self,
        lgbm_config: dict[str, Any],
        *,
        drop_features: tuple[str, ...] = (),
        cap_bounds: dict[str, tuple[float, float]] | None = None,
        seed: int = 1337,
    ) -> None:
        self.inner = LGBMDetector(lgbm_config, seed=seed)
        self.drop_features = tuple(drop_features)
        self.cap_bounds = dict(cap_bounds or {})
        self._cap_index = {FEATURE_ORDER.index(k): v for k, v in self.cap_bounds.items()}
        self._keep = [
            i for i, name in enumerate(FEATURE_ORDER) if name not in self.drop_features
        ]

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply caps and column drops to a feature matrix."""
        X = np.asarray(X, dtype=X.dtype)
        if self._cap_index:
            X = X.copy()
            for index, (low, high) in self._cap_index.items():
                X[:, index] = np.clip(X[:, index], low, high)
        return X[:, self._keep]

    def fit(self, X: np.ndarray, y: np.ndarray) -> HardenedLGBMDetector:
        """Fit the inner LightGBM on the hardened training matrix."""
        self.inner.fit(self.transform(X), y)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Score the hardened feature matrix."""
        return self.inner.score(self.transform(X))

    def save(self, directory: Any) -> str:
        """Persist the inner LightGBM artifact."""
        return self.inner.save(directory)

    @classmethod
    def load(cls, directory: Any, filename: str) -> HardenedLGBMDetector:
        """Not used: hardened variants are evaluated in-process."""
        raise NotImplementedError("hardened variants are trained and scored in-process")

    def as_dict(self) -> dict[str, Any]:
        """Serialisable description."""
        payload = super().as_dict()
        payload["drop_features"] = list(self.drop_features)
        payload["cap_bounds"] = {k: list(v) for k, v in self.cap_bounds.items()}
        return payload


def legit_cap_bounds(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: tuple[str, ...],
    *,
    lower_q: float = 0.001,
    upper_q: float = 0.999,
) -> dict[str, tuple[float, float]]:
    """Quantile range of each named feature on legitimate training rows."""
    legit = X_train[np.asarray(y_train) == 0]
    bounds: dict[str, tuple[float, float]] = {}
    for name in feature_names:
        column = legit[:, FEATURE_ORDER.index(name)]
        low, high = np.quantile(column, [lower_q, upper_q])
        bounds[name] = (float(low), float(high))
    return bounds
