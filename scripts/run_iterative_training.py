#!/usr/bin/env python
"""Iterative adversarial training (3 rounds) vs the clean model and the 1k-row slice.

Each round re-crafts HopSkipJump evasions on training frauds against the current
model, adds them with the fraud label, and refits LightGBM on clean + all
adversarial rows accumulated so far. The number of evasions per round is a
configured share (``adversarial_share``) of the clean training frauds, and the
added evasions accumulate across rounds. Every model is evaluated on the same
validation-selected operating points: fixed validation FPR thresholds and the
cost-optimal threshold. Writes results/iterative_training_results.json.
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import UTC, datetime
from typing import Any

import numpy as np
from run_defence import _adaptive_attack, _clean_metrics, _cost_model

from ghostwire.config import load_config
from ghostwire.data.prepare import PreparedData
from ghostwire.defences.adversarial_training import (
    craft_training_evasions,
    fit_adversarially_trained_lgbm,
)
from ghostwire.eval import metrics
from ghostwire.eval.operating import (
    attach_test_metrics,
    configured_fprs,
    merge_attack_points,
    threshold_map,
    threshold_points,
)
from ghostwire.experiment import load_prepared, output_paths
from ghostwire.models.base import Detector, ThresholdBundle
from ghostwire.models.registry import git_commit
from ghostwire.models.store import load_all, load_thresholds
from ghostwire.phase2 import (
    add_run_args,
    load_resumable,
    load_run_config,
    make_signature,
    write_result,
)
from ghostwire.seeding import set_global_seed


def _cost_breakdown(
    detector: Detector,
    prepared: PreparedData,
    threshold: float,
    cost_model: metrics.CostModel,
) -> dict[str, Any]:
    """Split the test cost into review cost and missed-amount cost."""
    scores = detector.score(prepared.X("test"))
    y = prepared.y("test")
    amounts = prepared.amounts("test")
    counts = metrics.confusion(y, scores, threshold)
    missed = (scores < threshold) & (y == 1)
    missed_amounts = amounts[missed].astype(np.float64)
    capped = (
        np.minimum(missed_amounts, cost_model.missed_cost_cap)
        if cost_model.missed_cost_cap is not None
        else missed_amounts
    )
    return {
        "fp": counts["fp"],
        "fn": counts["fn"],
        "review_cost": counts["fp"] * cost_model.review_cost,
        "missed_amount_sum": float(missed_amounts.sum()),
        "missed_amount_sum_capped": float(capped.sum()),
        "total_cost": counts["fp"] * cost_model.review_cost + float(capped.sum()),
    }


def _fit_with_evasions(
    prepared: PreparedData,
    evasions: list[np.ndarray],
    lgbm_params: dict[str, Any],
    seed: int,
) -> tuple[Detector, dict[str, Any]]:
    stacked = (
        np.concatenate(evasions, axis=0)
        if evasions
        else np.zeros((0, prepared.X("train").shape[1]), dtype=np.float32)
    )
    return fit_adversarially_trained_lgbm(prepared, stacked, lgbm_params, seed=seed)


def _select_threshold(
    detector: Detector,
    prepared: PreparedData,
    cost_model: metrics.CostModel,
) -> tuple[float, dict[str, Any]]:
    selection = metrics.select_threshold_min_cost(
        prepared.y("val"), detector.score(prepared.X("val")), prepared.amounts("val"), cost_model
    )
    return float(selection["threshold"]), selection


def main(argv: list[str] | None = None) -> int:
    """Run iterative adversarial training and the single-round slice comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--models-config", default="configs/models.yaml")
    parser.add_argument("--eval-config", default="configs/eval.yaml")
    parser.add_argument("--threat-config", default="configs/threat_model.yaml")
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    add_run_args(parser)
    args = parser.parse_args(argv)

    run_cfg = load_run_config(args.run_config, smoke=args.smoke)
    data_cfg = load_config(args.data_config)
    models_cfg = load_config(args.models_config)
    eval_cfg = load_config(args.eval_config)
    threat_cfg = load_config(args.threat_config)
    seed = int(run_cfg.get("seed", data_cfg.get("seed", 1337)))

    iter_cfg = run_cfg["iterative_training"]
    rounds = int(iter_cfg["rounds"])
    adversarial_share = float(iter_cfg.get("adversarial_share", 0.05))
    slice_n = int(iter_cfg["one_round_slice_evasions"])
    budget = int(run_cfg["hsj_budget"])
    samples = int(args.samples if args.samples is not None else run_cfg["n_fraud_samples"])
    workers = int(args.workers if args.workers is not None else run_cfg.get("workers", 1))
    max_test = samples or None
    val_fprs = configured_fprs(run_cfg)
    title = "iterative_training"
    signature = make_signature(
        title,
        rounds=rounds,
        adversarial_share=adversarial_share,
        one_round_slice_evasions=slice_n,
        samples=samples,
        budget=budget,
        seed=seed,
        operating_points=val_fprs,
        version=2,
    )

    results_dir, models_dir = output_paths(data_cfg, synthetic=False)
    out_path = results_dir / "iterative_training_results.json"
    existing, complete = load_resumable(out_path, signature)
    if complete and not args.force:
        print(f"[{title}] skip: {out_path} already complete for this config", flush=True)
        return 0

    set_global_seed(seed)
    prepared = load_prepared(data_cfg, synthetic=False)
    detectors = load_all(models_dir)
    thresholds = load_thresholds(models_dir)
    clean_lgbm = detectors["lgbm"]
    clean_threshold = float(thresholds["lgbm"])
    cost_model = _cost_model(eval_cfg)
    fpr_points = [float(v) for v in eval_cfg["metrics"]["fpr_points"]]

    clean_frauds = int(prepared.y("train").sum())
    per_round = max(1, int(round(adversarial_share * clean_frauds)))
    print(f"clean train frauds={clean_frauds}, rounds={rounds}, "
          f"adversarial_share={adversarial_share:g} -> per-round evasions={per_round}, "
          f"slice evasions={slice_n}", flush=True)

    y_val, val_amounts = prepared.y("val"), prepared.amounts("val")
    y_test, test_amounts = prepared.y("test"), prepared.amounts("test")

    def build_points(
        model: Detector, selection: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Thresholds on validation and test metrics at every operating point."""
        val_scores = model.score(prepared.X("val"))
        points = threshold_points(
            y_val, val_scores, val_amounts, cost_model, val_fprs, cost_selection=selection
        )
        attach_test_metrics(
            points,
            y_test,
            model.score(prepared.X("test")),
            test_amounts,
            cost_model,
            fpr_points,
        )
        return points

    clean_selection = metrics.select_threshold_min_cost(
        y_val, clean_lgbm.score(prepared.X("val")), val_amounts, cost_model
    )
    clean_points = build_points(clean_lgbm, clean_selection)
    clean_threshold = float(clean_points["cost_optimal"]["threshold"])

    payload: dict[str, Any] = existing if existing is not None else {}
    payload.update(
        {
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "host": {"python": platform.python_version(), "platform": platform.platform()},
            "dataset": data_cfg["dataset"]["name"],
            "seed": seed,
            "cost_model": cost_model.to_dict(),
            "config": {
                "rounds": rounds,
                "adversarial_share": adversarial_share,
                "per_round_evasions": per_round,
                "one_round_slice_evasions": slice_n,
                "query_budget": budget,
                "adaptive_attack_samples": max_test,
                "operating_points": val_fprs,
            },
            "operating_points": {
                "val_fprs": val_fprs,
                "threshold_selection": "validation split only (fixed val FPR + min cost)",
            },
            "run_signature": signature,
            "complete": False,
        }
    )
    payload.setdefault("rounds", [])

    # ---------------------------------------------------------------- iterative
    evasions: list[np.ndarray] = []
    current = clean_lgbm
    current_threshold = clean_threshold
    rounds_log: list[dict[str, Any]] = []
    for round_index in range(1, rounds + 1):
        print(f"[round {round_index}/{rounds}] crafting {per_round} training evasions ...",
              flush=True)
        crafted, diag = craft_training_evasions(
            prepared,
            {"lgbm": current},
            ThresholdBundle({"lgbm": current_threshold}),
            threat_cfg,
            query_budget=budget,
            max_frauds=per_round,
            workers=workers,
            seed=seed,
        )
        evasions.append(crafted)
        print(f"[round {round_index}/{rounds}] refitting LightGBM ...", flush=True)
        model, fit_info = _fit_with_evasions(prepared, evasions, models_cfg["lgbm"], seed)
        thr, selection = _select_threshold(model, prepared, cost_model)
        rounds_log.append(
            {
                "round": round_index,
                "crafted_this_round": int(len(crafted)),
                "cumulative_evasions": int(sum(len(e) for e in evasions)),
                "queries_total": diag["queries_total"],
                "queries_per_sample": diag["queries_per_sample"],
                "constraint_violations": diag["constraint_violations"],
                "threshold": thr,
                "threshold_selection": selection,
                **fit_info,
            }
        )
        current = model
        current_threshold = thr
        # Incremental checkpoint after every round.
        payload["rounds"] = rounds_log
        write_result(out_path, payload)

    iterative_metrics = _clean_metrics(
        current, prepared, current_threshold, cost_model, fpr_points
    )
    total_evasions = int(sum(len(e) for e in evasions))
    iterative_share = total_evasions / (clean_frauds + total_evasions)
    iterative_selection = metrics.select_threshold_min_cost(
        y_val, current.score(prepared.X("val")), val_amounts, cost_model
    )
    iterative_points = build_points(current, iterative_selection)
    current_threshold = float(iterative_points["cost_optimal"]["threshold"])
    print("adaptive attack vs clean model ...", flush=True)
    clean_attack = _adaptive_attack(
        prepared,
        clean_lgbm,
        clean_threshold,
        threat_cfg,
        query_budget=budget,
        max_samples=max_test,
        workers=workers,
        seed=seed,
        operating_points=threshold_map(clean_points),
    )
    merge_attack_points(clean_points, clean_attack["asr_by_operating_point"])
    print("adaptive attack vs iterative model ...", flush=True)
    iterative_attack = _adaptive_attack(
        prepared,
        current,
        current_threshold,
        threat_cfg,
        query_budget=budget,
        max_samples=max_test,
        workers=workers,
        seed=seed,
        operating_points=threshold_map(iterative_points),
    )
    merge_attack_points(iterative_points, iterative_attack["asr_by_operating_point"])

    # ---------------------------------------------------- single-round slice
    print("re-running the single-round slice ...", flush=True)
    slice_features, slice_diag = craft_training_evasions(
        prepared,
        {"lgbm": clean_lgbm},
        ThresholdBundle({"lgbm": clean_threshold}),
        threat_cfg,
        query_budget=budget,
        max_frauds=slice_n,
        workers=workers,
        seed=seed,
    )
    slice_model, slice_fit = _fit_with_evasions(
        prepared, [slice_features], models_cfg["lgbm"], seed
    )
    slice_threshold, slice_selection = _select_threshold(slice_model, prepared, cost_model)
    slice_points = build_points(slice_model, slice_selection)
    slice_metrics = _clean_metrics(
        slice_model, prepared, slice_threshold, cost_model, fpr_points
    )
    print(f"adaptive attack vs {slice_n}-row slice ...", flush=True)
    slice_attack = _adaptive_attack(
        prepared,
        slice_model,
        slice_threshold,
        threat_cfg,
        query_budget=budget,
        max_samples=max_test,
        workers=workers,
        seed=seed,
        operating_points=threshold_map(slice_points),
    )
    merge_attack_points(slice_points, slice_attack["asr_by_operating_point"])

    clean_metrics = _clean_metrics(clean_lgbm, prepared, clean_threshold, cost_model, fpr_points)

    historical_path = results_dir / "defence_results.json"
    historical = (
        json.loads(historical_path.read_text("utf-8"))
        if historical_path.exists()
        else None
    )

    def variant(
        name: str,
        model: Detector,
        threshold: float,
        threshold_source: str,
        clean: dict[str, Any],
        attack: dict[str, Any],
        extra: dict[str, Any],
        operating_points: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "name": name,
            "threshold": threshold,
            "threshold_source": threshold_source,
            **extra,
            "operating_points": operating_points,
            "val": clean["val"],
            "test": clean["test"],
            "cost_breakdown_test": _cost_breakdown(model, prepared, threshold, cost_model),
            "attack": attack,
        }

    payload.update(
        {
            "rounds": rounds_log,
            "iterative": variant(
                "lgbm_iterative_adversarial_training",
                current,
                current_threshold,
                "val_min_cost",
                iterative_metrics,
                iterative_attack,
                {
                    "cumulative_evasions": total_evasions,
                    "augmented_fraud_share": iterative_share,
                },
                iterative_points,
            ),
            "one_round_1000": variant(
                "lgbm_adversarial_training_slice",
                slice_model,
                slice_threshold,
                "val_min_cost",
                slice_metrics,
                slice_attack,
                {
                    "cumulative_evasions": slice_n,
                    "label": f"{slice_n:,}-row slice",
                    "craft_diagnostics": slice_diag,
                    "threshold_selection": slice_selection,
                    **slice_fit,
                },
                slice_points,
            ),
            "clean": variant(
                "lgbm_clean",
                clean_lgbm,
                clean_threshold,
                "val_min_expected_cost",
                clean_metrics,
                clean_attack,
                {},
                clean_points,
            ),
            "historical_1000_row_slice": (
                {
                    "source": "results/defence_results.json",
                    "before_test_cost_per_1k": historical["before"]["test"]["cost_per_1k"],
                    "after_test_cost_per_1k": historical["after"]["test"]["cost_per_1k"],
                    "before_test_confusion": historical["before"]["test"]["confusion"],
                    "after_test_confusion": historical["after"]["test"]["confusion"],
                    "before_asr_detected": historical["before"]["attack"]["asr_detected"],
                    "after_asr_detected": historical["after"]["attack"]["asr_detected"],
                    "before_threshold": historical["before"]["threshold"],
                    "after_threshold": historical["after"]["threshold"],
                    "cost_increase": (
                        historical["after"]["test"]["cost_per_1k"]
                        - historical["before"]["test"]["cost_per_1k"]
                    ),
                }
                if historical
                else {}
            ),
            "complete": True,
        }
    )
    write_result(out_path, payload)
    print(f"wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
