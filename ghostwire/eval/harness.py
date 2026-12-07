"""Evaluation harness: freeze thresholds on validation, report on test.

The test split is touched exactly once per detector, with a threshold that was
selected before any test score was computed. There is no test-time tuning.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ghostwire.data.prepare import PreparedData
from ghostwire.eval import metrics
from ghostwire.eval.plots import plot_pr_curves, save_json
from ghostwire.models.base import Detector, ThresholdBundle
from ghostwire.models.registry import git_commit
from ghostwire.models.store import save_thresholds
from ghostwire.paths import ensure_dir, project_path


@dataclass
class DetectorScores:
    """Cached scores for every detector on one split."""

    name: str
    y: np.ndarray
    amounts: np.ndarray
    scores: dict[str, np.ndarray]


def score_detectors(detectors: dict[str, Detector], X: np.ndarray) -> dict[str, np.ndarray]:
    """Score ``X`` with every detector."""
    return {name: detector.score(X) for name, detector in detectors.items()}


def collect_split_scores(
    prepared: PreparedData, detectors: dict[str, Detector], split: str
) -> DetectorScores:
    """Scores + labels + amounts for one split."""
    X = prepared.X(split)
    return DetectorScores(
        name=split,
        y=prepared.y(split),
        amounts=prepared.amounts(split),
        scores=score_detectors(detectors, X),
    )


def run_baseline(
    prepared: PreparedData,
    detectors: dict[str, Detector],
    eval_cfg: dict[str, Any],
    *,
    results_dir: str | Path | None = None,
    models_dir: str | Path | None = None,
    dataset_name: str = "paysim1",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate every detector, writing JSON, a markdown table and PR curves."""
    fpr_points = [float(v) for v in eval_cfg["metrics"]["fpr_points"]]
    cost_config = eval_cfg["cost"]
    cost_model = metrics.CostModel(
        review_cost=float(cost_config["review_cost"]),
        missed_cost_cap=(
            None
            if cost_config.get("missed_fraud_cost_cap") in (None, "none")
            else float(cost_config["missed_fraud_cost_cap"])
        ),
    )
    results_root = ensure_dir(results_dir or project_path("results"))

    val = collect_split_scores(prepared, detectors, "val")
    thresholds: dict[str, float] = {}
    threshold_records: dict[str, Any] = {}
    for name, scores in val.scores.items():
        selection = metrics.select_threshold_min_cost(
            val.y, scores, val.amounts, cost_model
        )
        thresholds[name] = selection["threshold"]
        threshold_records[name] = selection

    test = collect_split_scores(prepared, detectors, "test")

    detectors_payload: dict[str, Any] = {}
    curves: dict[str, dict[str, list[float]]] = {}
    for name in detectors:
        val_metrics = metrics.evaluate(
            val.y,
            val.scores[name],
            val.amounts,
            thresholds[name],
            cost_model,
            fpr_points=fpr_points,
        )
        test_metrics = metrics.evaluate(
            test.y,
            test.scores[name],
            test.amounts,
            thresholds[name],
            cost_model,
            fpr_points=fpr_points,
        )
        curves[name] = metrics.pr_curve(
            test.y, test.scores[name], eval_cfg["metrics"]["curve_points"]
        )
        detectors_payload[name] = {
            "kind": detectors[name].kind,
            "threshold": {
                "value": thresholds[name],
                "fit_split": "val",
                "strategy": "min_expected_cost",
                "selection": threshold_records[name],
            },
            "val": val_metrics,
            "test": test_metrics,
            "description": detectors[name].as_dict(),
        }

    curve_points = {
        name: metrics.pr_curve(test.y, test.scores[name], eval_cfg["metrics"]["curve_points"])
        for name in detectors
    }

    payload: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "host": {"python": platform.python_version(), "platform": platform.platform()},
        "dataset": {
            "name": dataset_name,
            "splits": prepared.meta["splits"],
            "provenance": prepared.provenance(),
        },
        "cost_model": cost_model.to_dict(),
        "fpr_points": fpr_points,
        "threshold_fit_split": "val",
        "frozen_thresholds": thresholds,
        "detectors": detectors_payload,
        "extra": extra or {},
    }

    save_json(payload, results_root / "baseline_metrics.json")
    plot_pr_curves(
        curves,
        results_root / "plots" / "pr_curves.png",
        f"PR curves on test ({dataset_name})",
    )
    save_json(
        {"dataset": dataset_name, "curves": curve_points},
        results_root / "pr_curves.json",
    )
    save_thresholds(
        ThresholdBundle(
            thresholds, {"fit_split": "val", "cost_model": cost_model.to_dict()}
        ),
        models_dir,
    )

    from ghostwire.eval.render import render_baseline_tables

    tables_dir = ensure_dir(results_root / "tables")
    for filename, markdown in render_baseline_tables(payload).items():
        (tables_dir / filename).write_text(markdown, encoding="utf-8")

    return payload
