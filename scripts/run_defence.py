#!/usr/bin/env python
"""Phase 2 minimum slice: adversarially train LightGBM, then test before/after.

Writes ``results/defence_results.json`` and ``results/tables/defence_results.md``.
Every number is measured by this script; none is hand-entered.
"""

from __future__ import annotations

import argparse
import platform
from datetime import UTC, datetime
from typing import Any

import numpy as np

from ghostwire.attacks.blackbox import hopskipjump
from ghostwire.attacks.constraints import batch_violations
from ghostwire.attacks.runner import build_context, score_coordinates
from ghostwire.config import load_config
from ghostwire.data.prepare import PreparedData
from ghostwire.defences.adversarial_training import (
    craft_training_evasions,
    fit_adversarially_trained_lgbm,
)
from ghostwire.eval import metrics
from ghostwire.eval.operating import asr_points
from ghostwire.eval.plots import save_json
from ghostwire.eval.render import render_defence_table
from ghostwire.experiment import load_prepared, output_paths
from ghostwire.features.registry import FEATURE_ORDER
from ghostwire.models.base import Detector, ThresholdBundle
from ghostwire.models.registry import git_commit
from ghostwire.models.store import load_all, load_thresholds
from ghostwire.paths import ensure_dir
from ghostwire.seeding import set_global_seed


def _cost_model(eval_cfg: dict[str, Any]) -> metrics.CostModel:
    cost = eval_cfg["cost"]
    cap = cost.get("missed_fraud_cost_cap")
    return metrics.CostModel(
        review_cost=float(cost["review_cost"]),
        missed_cost_cap=None if cap in (None, "none") else float(cap),
    )


def _clean_metrics(
    detector: Detector,
    prepared: PreparedData,
    threshold: float,
    cost_model: metrics.CostModel,
    fpr_points: list[float],
) -> dict[str, Any]:
    record: dict[str, Any] = {}
    for split in ("val", "test"):
        X = prepared.X(split)
        scores = detector.score(X)
        record[split] = metrics.evaluate(
            prepared.y(split),
            scores,
            prepared.amounts(split),
            threshold,
            cost_model,
            fpr_points=fpr_points,
        )
    return record


def _adaptive_attack(
    prepared: PreparedData,
    detector: Detector,
    threshold: float,
    threat_cfg: dict[str, Any],
    *,
    query_budget: int,
    max_samples: int | None,
    workers: int,
    seed: int,
    operating_points: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run HopSkipJump against ``detector`` itself and measure ASR."""
    detectors = {"lgbm": detector}
    thresholds = ThresholdBundle({"lgbm": float(threshold)})
    context = build_context(
        prepared,
        detectors,
        thresholds,
        threat_cfg,
        seed=seed,
        max_samples=max_samples,
        split="test",
    )
    crafted, diagnostics = hopskipjump(
        context.space,
        context.u_origin,
        extractor=context.extractor,
        scorer=detector.score,
        threshold=float(threshold),
        query_budget=int(query_budget),
        workers=int(workers),
    )
    records = context.space.decode(crafted)
    scores = score_coordinates(context, crafted)["lgbm"]
    detected = context.detected_before["lgbm"]
    denominator = int(detected.sum())
    result = {
        "name": "adaptive_hopskipjump",
        "query_budget": int(query_budget),
        "n_fraud": context.n_fraud,
        "detected_before": denominator,
        "threshold": float(threshold),
        "asr_detected": (
            float((scores[detected] < float(threshold)).mean())
            if denominator
            else float("nan")
        ),
        "asr_all": float((scores < float(threshold)).mean()),
        "queries_total": diagnostics["queries_total"],
        "queries_per_sample": diagnostics["queries_per_sample"],
        "constraint_violations": batch_violations(
            context.originals, records, context.threat_model
        ),
        "workers": int(workers),
    }
    if operating_points:
        stored = prepared.features.loc[
            context.txn_ids, list(FEATURE_ORDER)
        ].to_numpy(dtype=np.float32)
        before_scores = detector.score(stored)
        point_records = {
            key: {"threshold": float(value)} for key, value in operating_points.items()
        }
        result["asr_by_operating_point"] = asr_points(
            before_scores, scores, point_records
        )
    return result


def main(argv: list[str] | None = None) -> int:
    """Craft training evasions, refit LightGBM, and write before/after results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/defence.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--models-config", default="configs/models.yaml")
    parser.add_argument("--eval-config", default="configs/eval.yaml")
    parser.add_argument("--threat-config", default="configs/threat_model.yaml")
    args = parser.parse_args(argv)

    defence_cfg = load_config(args.config)
    data_cfg = load_config(args.data_config)
    models_cfg = load_config(args.models_config)
    eval_cfg = load_config(args.eval_config)
    threat_cfg = load_config(args.threat_config)
    seed = int(defence_cfg.get("seed", data_cfg.get("seed", 1337)))
    set_global_seed(seed)

    prepared = load_prepared(data_cfg, synthetic=False)
    results_dir, models_dir = output_paths(data_cfg, synthetic=False)
    detectors = load_all(models_dir)
    thresholds = load_thresholds(models_dir)
    clean_lgbm = detectors["lgbm"]
    clean_threshold = float(thresholds["lgbm"])

    adv_cfg = defence_cfg["adversarial_training"]
    max_train = int(adv_cfg.get("max_train_frauds", 0)) or None
    print(f"crafting training evasions (budget={adv_cfg['query_budget']}, "
          f"max_train_frauds={max_train}, workers={adv_cfg['workers']}) ...", flush=True)
    evasion_features, craft_diag = craft_training_evasions(
        prepared,
        detectors,
        thresholds,
        threat_cfg,
        query_budget=int(adv_cfg["query_budget"]),
        max_frauds=max_train,
        workers=int(adv_cfg.get("workers", 1)),
        seed=seed,
    )
    print(f"  crafted {len(evasion_features)} evasions, "
          f"queries={craft_diag['queries_total']:,}, "
          f"violations={craft_diag['constraint_violations']}", flush=True)

    print("refitting LightGBM on clean + adversarial training rows ...", flush=True)
    defended_lgbm, fit_info = fit_adversarially_trained_lgbm(
        prepared, evasion_features, models_cfg["lgbm"], seed=seed
    )
    print(f"  fit rows={fit_info['augmented_fit_rows']:,} "
          f"frauds={fit_info['augmented_fit_frauds']:,}", flush=True)

    cost_model = _cost_model(eval_cfg)
    fpr_points = [float(v) for v in eval_cfg["metrics"]["fpr_points"]]

    val_scores = defended_lgbm.score(prepared.X("val"))
    selection = metrics.select_threshold_min_cost(
        prepared.y("val"), val_scores, prepared.amounts("val"), cost_model
    )
    defended_threshold = float(selection["threshold"])

    before_metrics = _clean_metrics(
        clean_lgbm, prepared, clean_threshold, cost_model, fpr_points
    )
    after_metrics = _clean_metrics(
        defended_lgbm, prepared, defended_threshold, cost_model, fpr_points
    )

    attack_cfg = defence_cfg["adaptive_attack"]
    max_test = int(attack_cfg.get("max_test_frauds", 0)) or None
    print(f"running adaptive attack against clean LightGBM "
          f"(budget={attack_cfg['query_budget']}, max_test_frauds={max_test}) ...", flush=True)
    before_attack = _adaptive_attack(
        prepared, clean_lgbm, clean_threshold, threat_cfg,
        query_budget=int(attack_cfg["query_budget"]),
        max_samples=max_test,
        workers=int(attack_cfg.get("workers", 1)),
        seed=seed,
    )
    print(f"  clean ASR (detected)={before_attack['asr_detected']:.4f}", flush=True)
    print("running adaptive attack against defended LightGBM ...", flush=True)
    after_attack = _adaptive_attack(
        prepared, defended_lgbm, defended_threshold, threat_cfg,
        query_budget=int(attack_cfg["query_budget"]),
        max_samples=max_test,
        workers=int(attack_cfg.get("workers", 1)),
        seed=seed,
    )
    print(f"  defended ASR (detected)={after_attack['asr_detected']:.4f}", flush=True)

    recall_key = "0.001"
    delta = {
        "test_recall": after_metrics["test"]["recall"] - before_metrics["test"]["recall"],
        "test_recall_at_0.001_fpr": (
            after_metrics["test"]["recall_at_fpr"][recall_key]["recall"]
            - before_metrics["test"]["recall_at_fpr"][recall_key]["recall"]
        ),
        "test_precision": after_metrics["test"]["precision"]
        - before_metrics["test"]["precision"],
        "asr_detected": after_attack["asr_detected"] - before_attack["asr_detected"],
        "asr_all": after_attack["asr_all"] - before_attack["asr_all"],
    }

    payload: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "host": {"python": platform.python_version(), "platform": platform.platform()},
        "dataset": data_cfg["dataset"]["name"],
        "seed": seed,
        "threshold_fit_split": "val",
        "cost_model": cost_model.to_dict(),
        "config": {
            "adversarial_training": dict(adv_cfg),
            "adaptive_attack": dict(attack_cfg),
        },
        "adversarial_training": {
            **craft_diag,
            **fit_info,
            "threshold_selection": selection,
            "threshold_source": "val_min_cost",
        },
        "adaptive_attack": {
            "name": str(attack_cfg["name"]),
            "query_budget": int(attack_cfg["query_budget"]),
            "max_test_frauds": max_test,
            "n_test_frauds": before_attack["n_fraud"],
            "workers": int(attack_cfg.get("workers", 1)),
            "description": (
                "HopSkipJump is re-run against whichever model is evaluated "
                "(clean or defended); measured query spend is recorded."
            ),
        },
        "before": {
            "name": "lgbm_clean",
            "threshold": clean_threshold,
            "threshold_source": "phase1_frozen_val_min_cost",
            **before_metrics,
            "attack": before_attack,
        },
        "after": {
            "name": "lgbm_adversarial_training",
            "threshold": defended_threshold,
            "threshold_source": "val_min_cost",
            **after_metrics,
            "attack": after_attack,
        },
        "delta": delta,
        "extra": {"synthetic": False},
    }

    ensure_dir(results_dir)
    save_json(payload, results_dir / "defence_results.json")
    tables_dir = ensure_dir(results_dir / "tables")
    (tables_dir / "defence_results.md").write_text(
        render_defence_table(payload), encoding="utf-8"
    )
    print(f"wrote {results_dir / 'defence_results.json'}")
    print(f"wrote {tables_dir / 'defence_results.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
