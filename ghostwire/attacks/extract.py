"""Feature extraction for perturbed raw records.

Every attacked record is re-scored from scratch: the account history is re-queried
at the (possibly shifted) step and the full engineered vector is rebuilt. This is
the boundary that keeps the attack honest -- no cached feature vector is reused.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ghostwire.features.differentiable import features_from_raw_batch
from ghostwire.features.pipeline import HistoryStore
from ghostwire.features.registry import FEATURE_ORDER


class FeatureExtractor:
    """Rebuild feature matrices for raw record lists."""

    def __init__(self, history: HistoryStore, window: int = 24) -> None:
        self.history = history
        self.window = window

    def constants(self, records: list[dict[str, Any]]) -> list[dict[str, float]]:
        """History constants for each record at its own step."""
        return [
            self.history.constants(str(record["nameOrig"]), int(record["step"]))
            for record in records
        ]

    def __call__(self, records: list[dict[str, Any]]) -> np.ndarray:
        """Engineered feature matrix for ``records``."""
        constants = self.constants(records)
        rows = features_from_raw_batch(records, constants, window=self.window)
        return np.asarray(
            [[row[name] for name in FEATURE_ORDER] for row in rows], dtype=np.float32
        )

    def constants_batch(self, records: list[dict[str, Any]]) -> list[dict[str, float]]:
        """Alias used by the white-box path."""
        return self.constants(records)
