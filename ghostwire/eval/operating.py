"""Shared fixed-operating-point helpers for the Phase 2 comparisons.

Every variant in a comparison is evaluated at the same set of operating points:

* fixed validation false-positive rates (``operating_points.val_fprs`` in
  ``configs/phase2_run.yaml``) whose thresholds are the validation-score quantiles
  of legitimate rows, and
* the validation cost-optimal threshold (minimum expected cost).

Thresholds are always selected on the validation split. Test metrics and attack
success rates are then measured at those frozen thresholds.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ghostwire.eval import metrics

DEFAULT_FPRS: tuple[float, ...] = (0.01, 0.002)


def configured_fprs(run_cfg: dict[str, Any]) -> list[float]:
    """Return the configured validation FPR operating points."""
    block = run_cfg.get("operating_points", {}) or {}
    return [float(value) for value in block.get("val_fprs", DEFAULT_FPRS)]


def fpr_key(fpr: float) -> str:
    """Stable payload key for one validation FPR operating point."""
    return f"fpr_{float(fpr):g}"


def threshold_points(
    y_val: np.ndarray,
    val_scores: np.ndarray,
    val_amounts: np.ndarray,
    cost_model: metrics.CostModel,
    fprs: list[float],
    *,
    cost_selection: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Select the cost-optimal and fixed-FPR thresholds on validation rows."""
    y_val = np.asarray(y_val)
    val_scores = np.asarray(val_scores, dtype=np.float64)
    legit = val_scores[y_val == 0]
    fraud = val_scores[y_val == 1]
    if cost_selection is None:
        cost_selection = metrics.select_threshold_min_cost(
            y_val, val_scores, val_amounts, cost_model
        )
    cost_threshold = float(cost_selection["threshold"])
    points: dict[str, dict[str, Any]] = {
        "cost_optimal": {
            "label": "Cost-optimal",
            "kind": "val_min_expected_cost",
            "threshold": cost_threshold,
            "val_cost_mean_per_1k": float(
                cost_selection.get("val_cost_mean_per_1k", float("nan"))
            ),
            "val_realised_fpr": (
                float((legit >= cost_threshold).mean()) if legit.size else float("nan")
            ),
            "val_recall": (
                float((fraud >= cost_threshold).mean()) if fraud.size else float("nan")
            ),
        }
    }
    for fpr in fprs:
        threshold = metrics.threshold_at_fpr(legit, float(fpr))
        points[fpr_key(fpr)] = {
            "label": f"{float(fpr) * 100:g}% val FPR",
            "kind": "fixed_val_fpr",
            "target_val_fpr": float(fpr),
            "threshold": float(threshold),
            "val_realised_fpr": (
                float((legit >= threshold).mean()) if legit.size else float("nan")
            ),
            "val_recall": (
                float((fraud >= threshold).mean()) if fraud.size else float("nan")
            ),
        }
    return points


def attach_test_metrics(
    points: dict[str, dict[str, Any]],
    y_test: np.ndarray,
    test_scores: np.ndarray,
    test_amounts: np.ndarray,
    cost_model: metrics.CostModel,
    fpr_points: list[float],
) -> dict[str, dict[str, Any]]:
    """Add test-split metrics at each frozen operating threshold."""
    y_test = np.asarray(y_test)
    test_scores = np.asarray(test_scores, dtype=np.float64)
    for point in points.values():
        point["test"] = metrics.evaluate(
            y_test,
            test_scores,
            test_amounts,
            float(point["threshold"]),
            cost_model,
            fpr_points=fpr_points,
        )
    return points


def threshold_map(points: dict[str, dict[str, Any]]) -> dict[str, float]:
    """Map operating-point keys to their frozen thresholds."""
    return {key: float(point["threshold"]) for key, point in points.items()}


def asr_points(
    scores_before: np.ndarray,
    scores_after: np.ndarray,
    points: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Attack success rate at each operating threshold."""
    before = np.asarray(scores_before, dtype=np.float64)
    after = np.asarray(scores_after, dtype=np.float64)
    out: dict[str, dict[str, Any]] = {}
    for key, point in points.items():
        threshold = float(point["threshold"])
        flagged = before >= threshold
        evaded = after < threshold
        denominator = int(flagged.sum())
        out[key] = {
            "threshold": threshold,
            "detected_before": denominator,
            "n_fraud": int(len(before)),
            "asr_detected": (
                float(evaded[flagged].mean()) if denominator else float("nan")
            ),
            "asr_all": float(evaded.mean()) if len(before) else float("nan"),
        }
    return out


def merge_attack_points(
    points: dict[str, dict[str, Any]], attack_points: dict[str, dict[str, Any]]
) -> None:
    """Store the per-operating-point ASR inside each operating-point record."""
    for key, point in points.items():
        if key in attack_points:
            point["attack"] = attack_points[key]
