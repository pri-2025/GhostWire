"""Feature standardisation shared by the neural detectors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Standardizer:
    """Z-score scaling fitted on training features only."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> Standardizer:
        """Fit on a training matrix."""
        mean = X.mean(axis=0).astype(np.float64)
        std = X.std(axis=0).astype(np.float64)
        std = np.where(std < 1e-8, 1.0, std)
        return cls(mean=mean, std=std)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply the scaling (float32 in, float32 out)."""
        return ((X - self.mean) / self.std).astype(np.float32)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """Undo the scaling."""
        return (X * self.std + self.mean).astype(np.float32)

    def transform_torch(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the scaling to a torch tensor (keeps autograd intact)."""
        mean = torch.as_tensor(self.mean, dtype=x.dtype, device=x.device)
        std = torch.as_tensor(self.std, dtype=x.dtype, device=x.device)
        return (x - mean) / std

    def state(self) -> dict[str, np.ndarray]:
        """Arrays to persist alongside a model artifact."""
        return {"scaler_mean": self.mean, "scaler_std": self.std}
