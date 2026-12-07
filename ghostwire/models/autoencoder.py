"""Autoencoder anomaly detector trained on legitimate transactions only."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ghostwire.features.registry import N_FEATURES
from ghostwire.models.base import Detector
from ghostwire.models.preprocessing import Standardizer

ARTIFACT = "model.pt"


class AutoencoderNet(nn.Module):
    """Symmetric MLP autoencoder over standardised features."""

    def __init__(self, input_dim: int = N_FEATURES, hidden_dims: tuple[int, ...] = (32, 12),
                 latent_dim: int = 12) -> None:
        super().__init__()
        encoder: list[nn.Module] = []
        last = input_dim
        for width in hidden_dims:
            encoder += [nn.Linear(last, width), nn.ReLU()]
            last = width
        encoder.append(nn.Linear(last, latent_dim))
        self.encoder = nn.Sequential(*encoder)

        decoder: list[nn.Module] = [nn.Linear(latent_dim, hidden_dims[-1]), nn.ReLU()]
        widths = list(hidden_dims[::-1])
        for prev, nxt in zip(widths[:-1], widths[1:], strict=False):
            decoder += [nn.Linear(prev, nxt), nn.ReLU()]
        decoder.append(nn.Linear(widths[-1], input_dim))
        self.decoder = nn.Sequential(*decoder)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct ``x``."""
        return self.decoder(self.encoder(x))


class AutoencoderDetector(Detector):
    """Reconstruction-error anomaly detector.

    ``score`` is the mean squared reconstruction error in standardised feature
    space, calibrated to ``[0, 1]`` with a monotone map fitted on legitimate
    validation traffic so it can be combined with the classifiers.
    """

    name = "autoencoder"
    kind = "anomaly"

    def __init__(self, config: dict[str, Any], seed: int = 1337) -> None:
        self.config = dict(config)
        self.seed = seed
        self.net: AutoencoderNet | None = None
        self.scaler: Standardizer | None = None
        self.calibration: dict[str, float] = {"lo": 0.0, "hi": 1.0}
        self.n_legit_trained = 0
        self.history: list[dict[str, float]] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> AutoencoderDetector:
        """Train on the legitimate rows of ``X`` only."""
        legit = X[y.astype(bool) == False]  # noqa: E712 - explicit for readability
        if legit.shape[0] < 32:
            raise ValueError("not enough legitimate rows to train the autoencoder")
        self.n_legit_trained = int(legit.shape[0])
        torch.manual_seed(self.seed)
        self.scaler = Standardizer.fit(X)
        Xs = self.scaler.transform(legit)

        hidden = tuple(int(v) for v in self.config.get("hidden_dims", (32, 12)))
        self.net = AutoencoderNet(
            input_dim=Xs.shape[1],
            hidden_dims=hidden,
            latent_dim=int(self.config.get("latent_dim", hidden[-1])),
        )
        optimizer = torch.optim.Adam(
            self.net.parameters(),
            lr=float(self.config.get("lr", 2e-3)),
            weight_decay=1e-6,
        )
        X_t = torch.from_numpy(Xs)
        batch_size = int(self.config.get("batch_size", 2048))
        epochs = int(self.config.get("epochs", 12))
        generator = torch.Generator().manual_seed(self.seed)
        n = X_t.shape[0]
        self.net.train()
        for epoch in range(epochs):
            permutation = torch.randperm(n, generator=generator)
            total = 0.0
            for start in range(0, n, batch_size):
                index = permutation[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                batch = X_t[index]
                recon = self.net(batch)
                loss = ((recon - batch) ** 2).mean()
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * index.numel()
            self.history.append({"epoch": epoch, "reconstruction_mse": total / max(n, 1)})
        self.net.eval()

        # Monotone calibration on legitimate training residuals (no labels involved).
        with torch.no_grad():
            raw = ((self.net(X_t) - X_t) ** 2).mean(dim=1).numpy()
        self.calibration = {
            "lo": float(np.quantile(raw, 0.001)),
            "hi": float(np.quantile(raw, 0.999)),
        }
        return self

    def raw_error(self, X: np.ndarray) -> np.ndarray:
        """Uncalibrated mean squared reconstruction error."""
        if self.net is None or self.scaler is None:
            raise RuntimeError("detector is not fitted")
        with torch.no_grad():
            tensor = torch.from_numpy(self.scaler.transform(X))
            return ((self.net(tensor) - tensor) ** 2).mean(dim=1).numpy().astype(np.float64)

    def score(self, X: np.ndarray) -> np.ndarray:
        """Reconstruction error squashed into ``[0, 1]``."""
        raw = self.raw_error(X)
        lo, hi = self.calibration["lo"], self.calibration["hi"]
        scaled = (raw - lo) / max(hi - lo, 1e-12)
        return np.clip(scaled, 0.0, 1.0)

    def save(self, directory: str | Path) -> str:
        """Persist weights, scaler and calibration."""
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
                "calibration": self.calibration,
                "n_legit_trained": self.n_legit_trained,
                "history": self.history,
            },
            directory / ARTIFACT,
        )
        return ARTIFACT

    @classmethod
    def load(cls, directory: str | Path, filename: str = ARTIFACT) -> AutoencoderDetector:
        """Restore a saved autoencoder."""
        payload = torch.load(Path(directory) / filename, map_location="cpu", weights_only=False)
        detector = cls(payload["config"], seed=payload.get("seed", 1337))
        scaler = payload["scaler"]
        detector.scaler = Standardizer(mean=scaler["scaler_mean"], std=scaler["scaler_std"])
        hidden = tuple(int(v) for v in payload["config"].get("hidden_dims", (32, 12)))
        detector.net = AutoencoderNet(
            input_dim=int(scaler["scaler_mean"].shape[0]),
            hidden_dims=hidden,
            latent_dim=int(payload["config"].get("latent_dim", hidden[-1])),
        )
        detector.net.load_state_dict(payload["state_dict"])
        detector.net.eval()
        detector.calibration = payload["calibration"]
        detector.n_legit_trained = int(payload.get("n_legit_trained", 0))
        detector.history = payload.get("history", [])
        return detector
