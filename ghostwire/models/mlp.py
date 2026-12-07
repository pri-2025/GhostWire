"""PyTorch MLP detector with a focal loss, and the differentiable scoring path
that the white-box attacks differentiate through.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ghostwire.features.registry import N_FEATURES
from ghostwire.models.base import Detector
from ghostwire.models.preprocessing import Standardizer

ARTIFACT = "model.pt"


class FocalLoss(nn.Module):
    """Binary focal loss: down-weights the easy legitimate majority."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Focal loss for ``logits`` (raw) against ``targets`` in {0, 1}."""
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        prob = torch.sigmoid(logits)
        p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        return (alpha_t * (1.0 - p_t).pow(self.gamma) * ce).mean()


class MLPNet(nn.Module):
    """Small feed-forward classifier returning a single logit."""

    def __init__(self, input_dim: int = N_FEATURES, hidden_dims: tuple[int, ...] = (64, 32),
                 dropout: float = 0.2) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        last = input_dim
        for width in hidden_dims:
            layers += [nn.Linear(last, width), nn.ReLU(), nn.Dropout(dropout)]
            last = width
        layers.append(nn.Linear(last, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return logits of shape ``[B]``."""
        return self.net(x).squeeze(-1)


class MLPDetector(Detector):
    """Supervised neural detector; also the white-box attack surface."""

    name = "mlp"
    kind = "supervised"

    def __init__(self, config: dict[str, Any], seed: int = 1337) -> None:
        self.config = dict(config)
        self.seed = seed
        self.net: MLPNet | None = None
        self.scaler: Standardizer | None = None
        self.history: list[dict[str, float]] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> MLPDetector:
        """Train with Adam + focal loss, fully seeded."""
        torch.manual_seed(self.seed)
        self.scaler = Standardizer.fit(X)
        Xs = self.scaler.transform(X)
        hidden = tuple(int(v) for v in self.config.get("hidden_dims", (64, 32)))
        self.net = MLPNet(
            input_dim=Xs.shape[1],
            hidden_dims=hidden,
            dropout=float(self.config.get("dropout", 0.2)),
        )
        self.net.train()

        optimizer = torch.optim.Adam(
            self.net.parameters(),
            lr=float(self.config.get("lr", 2e-3)),
            weight_decay=float(self.config.get("weight_decay", 1e-4)),
        )
        loss_fn = FocalLoss(
            alpha=float(self.config.get("focal_alpha", 0.75)),
            gamma=float(self.config.get("focal_gamma", 2.0)),
        )
        X_t = torch.from_numpy(Xs)
        y_t = torch.from_numpy(y.astype(np.float32))
        batch_size = int(self.config.get("batch_size", 4096))
        epochs = int(self.config.get("epochs", 12))
        generator = torch.Generator().manual_seed(self.seed)
        n = X_t.shape[0]

        for epoch in range(epochs):
            permutation = torch.randperm(n, generator=generator)
            total = 0.0
            for start in range(0, n, batch_size):
                index = permutation[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                logits = self.net(X_t[index])
                loss = loss_fn(logits, y_t[index])
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * index.numel()
            self.history.append({"epoch": epoch, "loss": total / max(n, 1)})
        self.net.eval()
        return self

    def logits(self, features: torch.Tensor) -> torch.Tensor:
        """Logits for an *already standardised* feature tensor (autograd-friendly)."""
        if self.net is None:
            raise RuntimeError("detector is not fitted")
        return self.net(features)

    def score(self, X: np.ndarray) -> np.ndarray:
        """Fraud probability."""
        if self.net is None or self.scaler is None:
            raise RuntimeError("detector is not fitted")
        with torch.no_grad():
            tensor = torch.from_numpy(self.scaler.transform(X))
            probs = torch.sigmoid(self.net(tensor))
        return probs.numpy().astype(np.float64)

    @property
    def supports_gradients(self) -> bool:
        """The MLP is the differentiable model in the threat model."""
        return True

    def save(self, directory: str | Path) -> str:
        """Write weights, scaler and config into ``directory``."""
        if self.net is None or self.scaler is None:
            raise RuntimeError("detector is not fitted")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "config": self.config,
                "seed": self.seed,
                "scaler": self.scaler.state(),
                "history": self.history,
            },
            directory / ARTIFACT,
        )
        return ARTIFACT

    @classmethod
    def load(cls, directory: str | Path, filename: str = ARTIFACT) -> MLPDetector:
        """Restore a saved detector."""
        payload = torch.load(Path(directory) / filename, map_location="cpu", weights_only=False)
        detector = cls(payload["config"], seed=payload.get("seed", 1337))
        scaler = payload["scaler"]
        detector.scaler = Standardizer(mean=scaler["scaler_mean"], std=scaler["scaler_std"])
        hidden = tuple(int(v) for v in payload["config"].get("hidden_dims", (64, 32)))
        detector.net = MLPNet(
            input_dim=int(scaler["scaler_mean"].shape[0]),
            hidden_dims=hidden,
            dropout=float(payload["config"].get("dropout", 0.2)),
        )
        detector.net.load_state_dict(payload["state_dict"])
        detector.net.eval()
        detector.history = payload.get("history", [])
        return detector
