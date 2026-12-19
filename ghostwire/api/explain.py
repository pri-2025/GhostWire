"""SHAP-style feature explanations for analyst cases.

LightGBM's ``pred_contrib`` returns exact TreeSHAP contributions for a single row,
so no extra dependency is needed. Contributions are in the model's margin space
(log-odds) and include a base value.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ghostwire.api.schema import TransactionRequest
from ghostwire.api.service import ScoringService
from ghostwire.features.registry import FEATURE_ORDER


def shap_explanation(service: ScoringService, raw_payload: dict[str, Any]) -> dict[str, Any]:
    """Top TreeSHAP contributions for one stored transaction payload."""
    detector = service.detectors.get("lgbm")
    if detector is None or getattr(detector, "model", None) is None:
        return {
            "method": "tree_shap",
            "available": False,
            "reason": "LightGBM detector is not loaded",
            "base_value": 0.0,
            "contributions": [],
        }
    request = TransactionRequest(**raw_payload)
    features = service.build_features(request)
    booster = detector.model.booster_
    contrib = np.asarray(booster.predict(features, pred_contrib=True), dtype=np.float64)[0]
    feature_names = list(booster.feature_name())
    if len(feature_names) != len(FEATURE_ORDER) or any(
        name.startswith("Column_") for name in feature_names
    ):
        feature_names = list(FEATURE_ORDER)
    base_value = float(contrib[-1])
    items: list[dict[str, Any]] = []
    for index, name in enumerate(feature_names):
        items.append(
            {
                "feature": name,
                "value": float(features[0, index]),
                "contribution": float(contrib[index]),
            }
        )
    items.sort(key=lambda item: abs(item["contribution"]), reverse=True)
    return {
        "method": "tree_shap",
        "available": True,
        "space": "model margin (log-odds)",
        "base_value": base_value,
        "contributions": items[:10],
    }
