"""White-box gradient attacks on the MLP (FGSM, PGD, adaptive PGD).

The attack variable is the five-dimensional *raw* coordinate ``u`` (see
:mod:`ghostwire.attacks.space`). Gradients flow through the differentiable
raw -> feature transform, so the attacker can never move an engineered feature
directly: any change to ``log_amount`` or ``error_orig`` is a consequence of a
feasible change to the raw record.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from ghostwire.attacks.space import AttackSpace
from ghostwire.features.differentiable import HistoryConstants, raw_to_features
from ghostwire.models.autoencoder import AutoencoderDetector
from ghostwire.models.mlp import MLPDetector

LossFn = Callable[[torch.Tensor], torch.Tensor]


@dataclass
class AttackOutcome:
    """One crafted batch plus diagnostics."""

    u: np.ndarray
    epsilon: float
    steps: int
    loss_history: list[float] = field(default_factory=list)
    mean_linf_shift: float = 0.0


def build_loss(
    space: AttackSpace,
    constants: HistoryConstants,
    mlp: MLPDetector,
    *,
    autoencoder: AutoencoderDetector | None = None,
    adaptive_weight: float = 0.0,
) -> LossFn:
    """Classifier-evasion loss, optionally penalising autoencoder reconstruction error.

    Minimising ``softplus(logit)`` pushes the MLP towards class 0 (legitimate).
    Adding ``w * reconstruction_mse`` makes the same perturbation look *normal* to
    the autoencoder, which is the adaptive attack.
    """

    def loss(u: torch.Tensor) -> torch.Tensor:
        raw = space.decode_torch(u)
        features = raw_to_features(raw, constants).to(torch.float32)
        scaled = mlp.scaler.transform_torch(features)
        logits = mlp.logits(scaled)
        total = F.softplus(logits).mean()
        if autoencoder is not None and adaptive_weight > 0.0:
            ae_scaled = autoencoder.scaler.transform_torch(features)
            recon = autoencoder.net(ae_scaled)
            total = total + adaptive_weight * ((recon - ae_scaled) ** 2).mean()
        return total

    return loss


def _project(u: torch.Tensor, origin: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Project onto the L-infinity ball around ``origin`` intersected with [0, 1]^5."""
    lower = (origin - epsilon).clamp(0.0, 1.0)
    upper = (origin + epsilon).clamp(0.0, 1.0)
    return torch.minimum(torch.maximum(u, lower), upper)


def fgsm(
    loss_fn: LossFn,
    u_origin: torch.Tensor,
    epsilon: float,
    *,
    project: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor] = _project,
) -> AttackOutcome:
    """One-step sign-gradient attack."""
    u = u_origin.detach().clone().requires_grad_(True)
    loss = loss_fn(u)
    grad = torch.autograd.grad(loss, u)[0]
    u_adv = project(u_origin - epsilon * grad.sign(), u_origin, epsilon)
    return AttackOutcome(
        u=u_adv.detach().numpy(),
        epsilon=epsilon,
        steps=1,
        loss_history=[float(loss.detach())],
        mean_linf_shift=float((u_adv - u_origin).abs().max().detach()),
    )


def pgd(
    loss_fn: LossFn,
    u_origin: torch.Tensor,
    epsilon: float,
    *,
    steps: int,
    step_size: float,
    project: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor] = _project,
) -> AttackOutcome:
    """Projected gradient descent in raw space with a fixed number of steps."""
    u = u_origin.detach().clone()
    history: list[float] = []
    for _ in range(steps):
        u = u.clone().requires_grad_(True)
        loss = loss_fn(u)
        grad = torch.autograd.grad(loss, u)[0]
        history.append(float(loss.detach()))
        u = project(u.detach() - step_size * grad.sign(), u_origin, epsilon)
    return AttackOutcome(
        u=u.detach().numpy(),
        epsilon=epsilon,
        steps=steps,
        loss_history=history,
        mean_linf_shift=float((u - u_origin).abs().max().detach()),
    )


def repair_only(space: AttackSpace, u_origin: np.ndarray) -> AttackOutcome:
    """The epsilon=0 baseline: only the balance repair is applied.

    This isolates how much evasion comes purely from presenting consistent
    bookkeeping, which is a real capability the attacker has before any optimisation.
    """
    return AttackOutcome(u=u_origin.copy(), epsilon=0.0, steps=0, mean_linf_shift=0.0)


def attack_summary(outcome: AttackOutcome) -> dict[str, Any]:
    """JSON-safe summary of an attack run."""
    return {
        "epsilon": outcome.epsilon,
        "steps": outcome.steps,
        "mean_linf_shift": outcome.mean_linf_shift,
        "final_loss": outcome.loss_history[-1] if outcome.loss_history else float("nan"),
        "initial_loss": outcome.loss_history[0] if outcome.loss_history else float("nan"),
    }
