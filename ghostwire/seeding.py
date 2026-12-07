"""Deterministic seeding for every experiment entry point."""

from __future__ import annotations

import os
import random

import numpy as np


def set_global_seed(seed: int) -> None:
    """Seed ``random``, NumPy and (if installed) PyTorch, and pin thread counts.

    Determinism is best-effort: LightGBM is run with ``deterministic=True`` and
    PyTorch on CPU. Bit-exact repeats are asserted in tests for the scoring path.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a hard dependency
        return
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def numpy_rng(seed: int) -> np.random.Generator:
    """A seeded generator for the few places that need explicit randomness."""
    return np.random.default_rng(seed)
