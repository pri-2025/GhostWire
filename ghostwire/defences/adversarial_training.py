"""Adversarial training for the LightGBM detector.

Adversarial examples are crafted on the *training* split only, with the same
black-box attack used in evaluation. They are added to the training matrix with
the fraud label, and the standard :class:`~ghostwire.models.lgbm.LGBMDetector`
is refit. The detection path still consumes only engineered features.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ghostwire.attacks.blackbox import hopskipjump
from ghostwire.attacks.constraints import batch_violations
from ghostwire.attacks.runner import build_context
from ghostwire.data.prepare import PreparedData
from ghostwire.models.base import Detector, ThresholdBundle
from ghostwire.models.lgbm import LGBMDetector


def craft_training_evasions(
    prepared: PreparedData,
    detectors: dict[str, Detector],
    thresholds: ThresholdBundle,
    threat_cfg: dict[str, Any],
    *,
    query_budget: int,
    max_frauds: int | None,
    workers: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Craft black-box evasions on training-split frauds and return their features."""
    context = build_context(
        prepared,
        detectors,
        thresholds,
        threat_cfg,
        seed=seed,
        max_samples=max_frauds,
        split="train",
    )
    crafted, diagnostics = hopskipjump(
        context.space,
        context.u_origin,
        extractor=context.extractor,
        scorer=detectors["lgbm"].score,
        threshold=float(thresholds["lgbm"]),
        query_budget=int(query_budget),
        workers=int(workers),
    )
    records = context.space.decode(crafted)
    features = context.extractor(records)
    diagnostics = {
        **diagnostics,
        "split": "train",
        "n_frauds_crafted": context.n_fraud,
        "constraint_violations": batch_violations(
            context.originals, records, context.threat_model
        ),
    }
    return features, diagnostics


def fit_adversarially_trained_lgbm(
    prepared: PreparedData,
    evasion_features: np.ndarray,
    lgbm_config: dict[str, Any],
    *,
    seed: int,
) -> tuple[LGBMDetector, dict[str, Any]]:
    """Refit LightGBM on clean training rows plus labelled training evasions."""
    X_clean, y_clean = prepared.X("train"), prepared.y("train")
    evasions = np.asarray(evasion_features, dtype=X_clean.dtype)
    y_evasion = np.ones(len(evasions), dtype=y_clean.dtype)
    X_fit = np.concatenate([X_clean, evasions], axis=0)
    y_fit = np.concatenate([y_clean, y_evasion], axis=0)
    detector = LGBMDetector(lgbm_config, seed=seed).fit(X_fit, y_fit)
    info = {
        "clean_fit_rows": int(len(X_clean)),
        "clean_fit_frauds": int(y_clean.sum()),
        "evasion_rows": int(len(evasions)),
        "augmented_fit_rows": int(len(X_fit)),
        "augmented_fit_frauds": int(y_fit.sum()),
    }
    return detector, info
