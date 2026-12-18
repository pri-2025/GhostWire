"""LightGBM supervised detector."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from ghostwire.models.base import Detector

ARTIFACT = "model.lgbm.txt"


class LGBMDetector(Detector):
    """Gradient-boosted trees with ``scale_pos_weight`` for the ~0.13% fraud rate."""

    name = "lgbm"
    kind = "supervised"

    def __init__(self, params: dict[str, Any], seed: int = 1337) -> None:
        self.params = dict(params)
        self.seed = seed
        self.model: lgb.LGBMClassifier | None = None
        self.scale_pos_weight: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> LGBMDetector:
        """Fit with class weighting derived from the training split."""
        positives = float(y.sum())
        negatives = float(len(y) - positives)
        if positives < 1:
            raise ValueError("training split contains no frauds")
        self.scale_pos_weight = negatives / positives
        self.model = lgb.LGBMClassifier(
            **self.params,
            objective="binary",
            scale_pos_weight=self.scale_pos_weight,
            random_state=self.seed,
            verbose=-1,
        )
        self.model.fit(X, y)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Fraud probability from the boosted ensemble."""
        if self.model is None:
            raise RuntimeError("detector is not fitted")
        # ``booster_.predict`` gives the same probabilities as ``predict_proba``
        # without sklearn's per-call validation overhead, which dominates when the
        # black-box oracle scores one candidate at a time.
        return self.model.booster_.predict(X).astype(np.float64)

    def feature_importance(self) -> np.ndarray:
        """Split-count importance, for the model card."""
        if self.model is None:
            raise RuntimeError("detector is not fitted")
        return np.asarray(self.model.feature_importances_, dtype=np.float64)

    def save(self, directory: str | Path) -> str:
        """Write the LightGBM text model into ``directory``."""
        if self.model is None:
            raise RuntimeError("detector is not fitted")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.booster_.save_model(str(directory / ARTIFACT))
        return ARTIFACT

    @classmethod
    def load(cls, directory: str | Path, filename: str = ARTIFACT) -> LGBMDetector:
        """Restore from a text model (params are re-read from the booster)."""
        booster = lgb.Booster(model_file=str(Path(directory) / filename))
        detector = cls(params={"n_estimators": booster.num_trees()})
        detector.model = lgb.LGBMClassifier()
        detector.model._Booster = booster
        detector.model.fitted_ = True
        detector.model._n_features = len(booster.feature_name())
        detector.model.n_features_in_ = len(booster.feature_name())
        detector.model._classes = np.array([0, 1])
        return detector

    def as_dict(self) -> dict[str, Any]:
        """Serialisable description including the imbalance weight."""
        payload = super().as_dict()
        payload["scale_pos_weight"] = self.scale_pos_weight
        return payload
