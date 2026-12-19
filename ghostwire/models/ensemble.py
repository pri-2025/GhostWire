"""Weighted ensemble over classifiers and anomaly detectors.

Member scores live on different scales, so each is standardised against
*legitimate* calibration rows before combination. The weights come from
``configs/models.yaml``; the per-member centre/scale and the resulting threshold
are frozen on validation data and written into the artifact.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ghostwire.models.base import Detector

ARTIFACT = "model.json"
FUSION_RULES: tuple[str, ...] = ("weighted", "max", "any")


class EnsembleDetector(Detector):
    """Fraud score = weighted sum of standardised member scores."""

    name = "ensemble"
    kind = "supervised"

    def __init__(
        self,
        members: dict[str, Detector],
        weights: dict[str, float],
        seed: int = 1337,
        mode: str = "weighted",
        member_thresholds: dict[str, float] | None = None,
    ) -> None:
        if mode not in FUSION_RULES:
            raise ValueError(f"unknown fusion mode {mode!r}; choose from {FUSION_RULES}")
        self.members = dict(members)
        self.weights = {k: float(v) for k, v in weights.items() if k in self.members}
        if not self.weights:
            raise ValueError("ensemble needs at least one weight for a loaded member")
        self.seed = seed
        self.mode = mode
        self.member_thresholds = {
            k: float(v) for k, v in (member_thresholds or {}).items() if k in self.members
        }
        self.centres: dict[str, float] = {}
        self.scales: dict[str, float] = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> EnsembleDetector:
        """Calibrate member scores on the legitimate rows of ``X``.

        Members are assumed to be already trained; nothing about their weights is
        learned from labels here.
        """
        legit = X[np.asarray(y) == 0]
        if legit.shape[0] < 16:
            raise ValueError("not enough legitimate rows to calibrate the ensemble")
        for name in self.weights:
            member_scores = self.members[name].score(legit)
            centre = float(np.median(member_scores))
            spread = float(np.subtract(*np.quantile(member_scores, [0.75, 0.25])))
            self.centres[name] = centre
            self.scales[name] = spread if spread > 1e-9 else max(float(np.std(member_scores)), 1e-9)
        return self

    def member_scores(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Raw member scores (for reporting and attack diagnostics)."""
        return {name: member.score(X) for name, member in self.members.items()}

    def score(self, X: np.ndarray) -> np.ndarray:
        """Combined fraud score (higher == more suspicious).

        ``weighted`` is the calibrated weighted average; ``max`` takes the largest
        calibrated member score; ``any`` returns 1.0 when any member is at or above
        its own frozen threshold and 0.0 otherwise.
        """
        raw_scores = {name: np.asarray(self.members[name].score(X), dtype=np.float64)
                      for name in self.weights}
        if self.mode == "any":
            flagged = np.zeros(X.shape[0], dtype=bool)
            for name, raw in raw_scores.items():
                if name not in self.member_thresholds:
                    raise ValueError(f"any-flag fusion needs a threshold for {name}")
                flagged |= raw >= self.member_thresholds[name]
            return flagged.astype(np.float64)
        calibrated = {}
        for name, raw in raw_scores.items():
            centre = self.centres.get(name, float(np.median(raw)))
            scale = self.scales.get(name, 1.0)
            calibrated[name] = (raw - centre) / scale
        if self.mode == "max":
            return np.max(np.stack(list(calibrated.values()), axis=0), axis=0)
        total = np.zeros(X.shape[0], dtype=np.float64)
        for name, weight in self.weights.items():
            total += weight * calibrated[name]
        return total

    def save(self, directory: str | Path) -> str:
        """Persist weights and calibration (members are stored separately)."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "weights": self.weights,
            "centres": self.centres,
            "scales": self.scales,
            "members": sorted(self.members),
            "seed": self.seed,
            "mode": self.mode,
            "member_thresholds": self.member_thresholds,
        }
        (directory / ARTIFACT).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return ARTIFACT

    @classmethod
    def load(
        cls, directory: str | Path, members: dict[str, Detector], filename: str = ARTIFACT
    ) -> EnsembleDetector:
        """Rebuild an ensemble around already-loaded member detectors."""
        payload = json.loads((Path(directory) / filename).read_text("utf-8"))
        detector = cls(
            members,
            payload["weights"],
            seed=payload.get("seed", 1337),
            mode=payload.get("mode", "weighted"),
            member_thresholds=payload.get("member_thresholds"),
        )
        detector.centres = {k: float(v) for k, v in payload["centres"].items()}
        detector.scales = {k: float(v) for k, v in payload["scales"].items()}
        return detector

    def as_dict(self) -> dict[str, Any]:
        """Serialisable description."""
        payload = super().as_dict()
        payload["weights"] = self.weights
        payload["members"] = sorted(self.members)
        payload["mode"] = self.mode
        if self.member_thresholds:
            payload["member_thresholds"] = self.member_thresholds
        return payload
