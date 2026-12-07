"""Metrics for a 0.13% positive class: PR-AUC, ROC-AUC, recall at fixed FPR, cost.

Accuracy is never used: with this imbalance it is meaningless. Every function here
takes already-computed scores; nothing is hardcoded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def safe_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """ROC-AUC, or NaN when only one class is present."""
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def safe_pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Average precision (PR-AUC), or NaN when there are no positives."""
    if y_true.sum() == 0:
        return float("nan")
    return float(average_precision_score(y_true, scores))


def threshold_at_fpr(legit_scores: np.ndarray, fpr: float) -> float:
    """Score threshold that flags ``fpr`` of legitimate traffic (right-tail)."""
    if legit_scores.size == 0:
        return float("inf")
    quantile = float(np.quantile(legit_scores, 1.0 - fpr))
    # Nudge past ties so the realised FPR does not exceed the target.
    return float(np.nextafter(quantile, np.inf))


def recall_at_fpr(y_true: np.ndarray, scores: np.ndarray, fpr: float) -> dict[str, float]:
    """Recall achieved at a fixed false-positive rate, plus the realised FPR."""
    legit = scores[y_true == 0]
    fraud = scores[y_true == 1]
    if legit.size == 0 or fraud.size == 0:
        return {
            "fpr": fpr,
            "threshold": float("nan"),
            "recall": float("nan"),
            "realised_fpr": float("nan"),
        }
    threshold = threshold_at_fpr(legit, fpr)
    return {
        "fpr": float(fpr),
        "threshold": threshold,
        "recall": float((fraud >= threshold).mean()),
        "realised_fpr": float((legit >= threshold).mean()),
    }


def confusion(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, int]:
    """Confusion counts at ``threshold``."""
    predicted = scores >= threshold
    positive = y_true == 1
    return {
        "tp": int(np.sum(predicted & positive)),
        "fp": int(np.sum(predicted & ~positive)),
        "tn": int(np.sum(~predicted & ~positive)),
        "fn": int(np.sum(~predicted & positive)),
    }


def false_positive_rate(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    """FPR at a fixed threshold."""
    negatives = y_true == 0
    if negatives.sum() == 0:
        return float("nan")
    return float(np.mean(scores[negatives] >= threshold))


def total_cost(
    y_true: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    *,
    review_cost: float,
    missed_cost_cap: float | None = None,
) -> float:
    """Expected cost: ``review_cost`` per alert + the amount lost per missed fraud."""
    predicted = scores >= threshold
    positives = y_true == 1
    false_alarms = int(np.sum(predicted & ~positives))
    missed = ~predicted & positives
    missed_amount = amounts[missed].astype(np.float64)
    if missed_cost_cap is not None:
        missed_amount = np.minimum(missed_amount, float(missed_cost_cap))
    return float(false_alarms * review_cost + missed_amount.sum())


@dataclass
class CostModel:
    """Business cost configuration (see configs/eval.yaml)."""

    review_cost: float = 8.0
    missed_cost_cap: float | None = 100_000.0

    def cost(self, y_true, scores, amounts, threshold) -> float:
        """Cost at one threshold."""
        return total_cost(
            y_true,
            scores,
            amounts,
            threshold,
            review_cost=self.review_cost,
            missed_cost_cap=self.missed_cost_cap,
        )

    def to_dict(self) -> dict[str, Any]:
        return {"review_cost": self.review_cost, "missed_cost_cap": self.missed_cost_cap}


def select_threshold_min_cost(
    y_true: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    cost_model: CostModel,
    *,
    n_candidates: int = 400,
) -> dict[str, Any]:
    """Pick the score threshold with the lowest expected cost.

    Only ever called with the validation split; the chosen value is frozen before
    the test split is touched.
    """
    if scores.size == 0:
        raise ValueError("cannot select a threshold from an empty score vector")
    quantiles = np.linspace(0.0, 1.0, n_candidates)
    candidates = np.unique(np.quantile(scores, quantiles))
    costs = np.array(
        [cost_model.cost(y_true, scores, amounts, float(t)) for t in candidates],
        dtype=np.float64,
    )
    best = int(np.argmin(costs))
    threshold = float(candidates[best])
    return {
        "threshold": threshold,
        "val_cost": float(costs[best]),
        "val_cost_mean_per_1k": float(costs[best] / max(len(scores), 1) * 1000.0),
        "n_candidates": int(candidates.size),
        "cost_range": [float(costs.min()), float(costs.max())],
    }


def evaluate(
    y_true: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    cost_model: CostModel,
    *,
    fpr_points: list[float],
) -> dict[str, Any]:
    """Full metric bundle for one detector on one split."""
    positives = int(y_true.sum())
    result: dict[str, Any] = {
        "n": int(y_true.size),
        "positives": positives,
        "prevalence": float(y_true.mean()) if y_true.size else float("nan"),
        "pr_auc": safe_pr_auc(y_true, scores),
        "roc_auc": safe_roc_auc(y_true, scores),
        "threshold": float(threshold),
        "recall_at_fpr": {
            f"{fpr:g}": recall_at_fpr(y_true, scores, fpr) for fpr in fpr_points
        },
        "confusion": confusion(y_true, scores, threshold),
        "realised_fpr": false_positive_rate(y_true, scores, threshold),
        "cost": cost_model.cost(y_true, scores, amounts, threshold),
    }
    result["precision"] = _precision_or_nan(result["confusion"])
    result["recall"] = _recall_or_nan(result["confusion"])
    result["cost_per_1k"] = result["cost"] / max(result["n"], 1) * 1000.0
    return result


def _precision_or_nan(counts: dict[str, int]) -> float:
    denominator = counts["tp"] + counts["fp"]
    return float(counts["tp"] / denominator) if denominator else float("nan")


def _recall_or_nan(counts: dict[str, int]) -> float:
    denominator = counts["tp"] + counts["fn"]
    return float(counts["tp"] / denominator) if denominator else float("nan")


def pr_curve(y_true: np.ndarray, scores: np.ndarray, n_points: int = 500) -> dict[str, list[float]]:
    """Downsampled precision-recall curve for plotting."""
    from sklearn.metrics import precision_recall_curve

    if y_true.sum() == 0:
        return {"precision": [], "recall": []}
    precision, recall, _ = precision_recall_curve(y_true, scores)
    if len(precision) > n_points:
        index = np.linspace(0, len(precision) - 1, n_points).astype(int)
        precision, recall = precision[index], recall[index]
    return {"precision": precision.tolist(), "recall": recall.tolist()}
