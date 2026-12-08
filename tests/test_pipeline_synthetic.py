"""End-to-end smoke test on the synthetic fixture (never reported metrics)."""

from __future__ import annotations

import copy
import json

import pytest

from ghostwire.attacks.runner import run_attacks
from ghostwire.config import load_config
from ghostwire.models.store import load_all, load_thresholds

pytestmark = [pytest.mark.synthetic, pytest.mark.slow]


def test_baseline_results_have_expected_shape(tiny_store) -> None:
    _, results_dir = tiny_store
    payload = json.loads((results_dir / "baseline_metrics.json").read_text("utf-8"))
    assert payload["threshold_fit_split"] == "val"
    assert payload["extra"]["synthetic"] is True
    for name, record in payload["detectors"].items():
        test = record["test"]
        assert 0.0 <= test["pr_auc"] <= 1.0, name
        assert 0.0 <= test["roc_auc"] <= 1.0, name
        for point in test["recall_at_fpr"].values():
            assert 0.0 <= point["recall"] <= 1.0
        assert test["cost"] >= 0.0
    assert (results_dir / "tables" / "baseline_metrics.md").exists()
    assert (results_dir / "plots" / "pr_curves.png").exists()


def test_attack_suite_produces_consistent_results(tiny_store, prepared) -> None:
    models_dir, results_dir = tiny_store
    detectors = load_all(models_dir)
    thresholds = load_thresholds(models_dir)

    threat_cfg = copy.deepcopy(load_config("configs/threat_model.yaml"))
    threat_cfg["budget"]["epsilon_grid"] = [0.1, 0.3]
    threat_cfg["budget"]["pgd_steps"] = 3
    threat_cfg["budget"]["adaptive_weights"] = [0.5]
    threat_cfg["blackbox"]["query_budgets"] = [12]

    payload = run_attacks(
        prepared,
        detectors,
        thresholds,
        threat_cfg,
        results_dir=results_dir,
        seed=1337,
        dataset_name="synthetic-ci-fixture",
        blackbox_max_samples=12,
    )

    assert (results_dir / "attack_results.json").exists()
    assert payload["meta"]["n_fraud_attacked"] > 0
    for target, record in payload["targets"].items():
        attacks = {point["attack"] for point in record["points"]}
        assert "repair_only" in attacks, target
        assert "pgd_mlp" in attacks, target
        for point in record["points"]:
            if point["detected_before"] == 0:
                # Honest denominator: a detector that caught nothing has no ASR.
                assert point["asr_detected"] != point["asr_detected"], (target, point["attack"])
            else:
                assert 0.0 <= point["asr_detected"] <= 1.0, (target, point["attack"])
            assert 0.0 <= point["asr_all"] <= 1.0
            assert point["n_fraud"] > 0
            assert point["constraint_violations"] == 0, (
                f"{target}/{point['attack']} violated the threat model"
            )
    blackbox_points = [
        point
        for point in payload["targets"]["lgbm"]["points"]
        if point["attack"] == "hopskipjump_lgbm"
    ]
    assert blackbox_points, "HopSkipJump did not produce any results"
    assert all(point["queries_total"] > 0 for point in blackbox_points)
