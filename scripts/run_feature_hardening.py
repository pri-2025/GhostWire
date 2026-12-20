#!/usr/bin/env python
"""Feature-hardening experiment: rank attacker-controlled features, then train
a model without them or with capped versions of them.

Ranking: for each mutable feature, replace it on test frauds with the legitimate
median and measure the mean absolute change in the LightGBM score. Hardened
variants are retrained with the same LightGBM config, thresholds are selected on
validation by minimum expected cost, and each variant is attacked adaptively with
HopSkipJump on a test-fraud sample.
"""

from __future__ import annotations

import argparse
import platform
from datetime import UTC, datetime
from typing import Any

import numpy as np
from run_defence import _clean_metrics, _cost_model

from ghostwire.attacks.blackbox import hopskipjump
from ghostwire.attacks.constraints import batch_violations
from ghostwire.attacks.runner import build_context, score_coordinates
from ghostwire.config import load_config
from ghostwire.data.prepare import PreparedData
from ghostwire.defences.feature_hardening import HardenedLGBMDetector, legit_cap_bounds
from ghostwire.eval import metrics
from ghostwire.eval.operating import (
    asr_points,
    attach_test_metrics,
    configured_fprs,
    merge_attack_points,
    threshold_map,
    threshold_points,
)
from ghostwire.experiment import load_prepared, output_paths
from ghostwire.features.registry import FEATURE_ORDER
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

MUTABLE = (
    "log_amount",
    "type_CASH_OUT",
    "type_TRANSFER",
    "error_orig",
    "error_dest",
    "amount_to_orig_balance",
    "log_orig_balance",
    "log_dest_balance",
    "hour_sin",
    "hour_cos",
    "log_gap",
    "prior_count_24h",
    "log_prior_amount_24h",
)


def _rank_features(
    detector: Detector,
    prepared: PreparedData,
    X_train_legit: np.ndarray,
) -> list[dict[str, Any]]:
    X_test = prepared.X("test")
    y_test = prepared.y("test")
    fraud_index = np.flatnonzero(y_test == 1)
    sample = fraud_index[:: max(len(fraud_index) // 5000, 1)]
    X_sample = X_test[sample]
    base = detector.score(X_sample)
    ranking: list[dict[str, Any]] = []
    for name in MUTABLE:
        j = FEATURE_ORDER.index(name)
        median = float(np.median(X_train_legit[:, j]))
        moved = X_sample.copy()
        moved[:, j] = median
        delta = np.abs(detector.score(moved) - base)
        ranking.append(
            {
                "feature": name,
                "legit_median": median,
                "mean_abs_score_change": float(delta.mean()),
                "median_abs_score_change": float(np.median(delta)),
            }
        )
    ranking.sort(key=lambda row: row["mean_abs_score_change"], reverse=True)
    return ranking


def _adaptive_asr(
    prepared: PreparedData,
    model: Detector,
    threshold: float,
    threat_cfg: dict[str, Any],
    *,
    seed: int,
    samples: int | None,
    budget: int,
    workers: int,
    operating_points: dict[str, float] | None = None,
) -> dict[str, Any]:
    context = build_context(
        prepared,
        {"lgbm": model},
        ThresholdBundle({"lgbm": threshold}),
        threat_cfg,
        seed=seed,
        max_samples=samples,
    )
    crafted, diagnostics = hopskipjump(
        context.space,
        context.u_origin,
        extractor=context.extractor,
        scorer=model.score,
        threshold=threshold,
        query_budget=budget,
        workers=workers,
    )
    scores = score_coordinates(context, crafted)["lgbm"]
    detected = context.detected_before["lgbm"]
    denom = int(detected.sum())
    result = {
        "query_budget": budget,
        "n_fraud": context.n_fraud,
        "detected_before": denom,
        "threshold": threshold,
        "asr_detected": float((scores[detected] < threshold).mean()) if denom else float("nan"),
        "asr_all": float((scores < threshold).mean()),
        "queries_per_sample": diagnostics["queries_per_sample"],
        "constraint_violations": batch_violations(
            context.originals, context.space.decode(crafted), context.threat_model
        ),
    }
    if operating_points:
        stored = prepared.features.loc[
            context.txn_ids, list(FEATURE_ORDER)
        ].to_numpy(dtype=np.float32)
        before_scores = model.score(stored)
        point_records = {
            key: {"threshold": float(value)} for key, value in operating_points.items()
        }
        result["asr_by_operating_point"] = asr_points(
            before_scores, scores, point_records
        )
    return result


def main(argv: list[str] | None = None) -> int:
    """Rank attacker-controlled features and evaluate hardened variants."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--models-config", default="configs/models.yaml")
    parser.add_argument("--eval-config", default="configs/eval.yaml")
    parser.add_argument("--threat-config", default="configs/threat_model.yaml")
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    add_run_args(parser)
    args = parser.parse_args(argv)

    run_cfg = load_run_config(args.run_config, smoke=args.smoke)
    data_cfg = load_config(args.data_config)
    models_cfg = load_config(args.models_config)
    eval_cfg = load_config(args.eval_config)
    threat_cfg = load_config(args.threat_config)
    seed = int(run_cfg.get("seed", data_cfg.get("seed", 1337)))
    samples = int(args.samples if args.samples is not None else run_cfg["n_fraud_samples"])
    budget = int(args.budget if args.budget is not None else run_cfg["hsj_budget"])
    workers = int(args.workers if args.workers is not None else run_cfg.get("workers", 1))
    val_fprs = configured_fprs(run_cfg)
    title = "feature_hardening"
    signature = make_signature(
        title,
        samples=samples,
        budget=budget,
        seed=seed,
        operating_points=val_fprs,
        version=2,
    )

    results_dir, models_dir = output_paths(data_cfg, synthetic=False)
    out_path = results_dir / "feature_hardening_results.json"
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

    y_val, val_amounts = prepared.y("val"), prepared.amounts("val")
    y_test, test_amounts = prepared.y("test"), prepared.amounts("test")

    def build_points(
        model: Detector, selection: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Select operating thresholds on validation and score test at each."""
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

    X_train, y_train = prepared.X("train"), prepared.y("train")
    legit_train = X_train[y_train == 0]
    stride = max(len(legit_train) // 500_000, 1)
    legit_sample = legit_train[::stride]

    payload: dict[str, Any] = existing if existing is not None else {}
    payload.update(
        {
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "host": {"python": platform.python_version(), "platform": platform.platform()},
            "dataset": data_cfg["dataset"]["name"],
            "seed": seed,
            "attack": {"samples": samples, "query_budget": budget, "workers": workers},
            "operating_points": {
                "val_fprs": val_fprs,
                "threshold_selection": "validation split only (fixed val FPR + min cost)",
            },
            "config": {
                "samples": samples,
                "query_budget": budget,
                "workers": workers,
                "operating_points": val_fprs,
            },
            "run_signature": signature,
            "complete": False,
        }
    )
    payload.setdefault("hardened", {})

    if "feature_ranking" not in payload or args.force:
        print("ranking attacker-controlled features by score movement ...", flush=True)
        payload["feature_ranking"] = _rank_features(clean_lgbm, prepared, legit_sample)
        write_result(out_path, payload)
    ranking = payload["feature_ranking"]
    for row in ranking[:8]:
        print(f"  {row['feature']}: {row['mean_abs_score_change']:.4f}", flush=True)
    top_names = tuple(row["feature"] for row in ranking)

    variants: dict[str, Any] = payload["hardened"]
    specs: list[tuple[str, tuple[str, ...], dict[str, tuple[float, float]]]] = [
        ("drop_top1", top_names[:1], {}),
        ("drop_top3", top_names[:3], {}),
        ("cap_top3", (), legit_cap_bounds(X_train, y_train, top_names[:3])),
    ]
    attack_samples = samples or None
    for label, drop, caps in specs:
        if label in variants and not args.force:
            print(f"hardened variant {label} already recorded; continuing", flush=True)
            continue
        print(f"training hardened variant {label} ...", flush=True)
        model = HardenedLGBMDetector(
            models_cfg["lgbm"], drop_features=drop, cap_bounds=caps, seed=seed
        ).fit(X_train, y_train)
        selection = metrics.select_threshold_min_cost(
            prepared.y("val"), model.score(prepared.X("val")), prepared.amounts("val"),
            cost_model,
        )
        threshold = float(selection["threshold"])
        points = build_points(model, selection)
        clean = _clean_metrics(model, prepared, threshold, cost_model, fpr_points)
        print(f"attacking {label} adaptively ...", flush=True)
        attack = _adaptive_asr(
            prepared, model, threshold, threat_cfg, seed=seed, samples=attack_samples,
            budget=budget, workers=workers, operating_points=threshold_map(points),
        )
        merge_attack_points(points, attack["asr_by_operating_point"])
        variants[label] = {
            "drop_features": list(drop),
            "cap_bounds": {k: list(v) for k, v in caps.items()},
            "threshold": threshold,
            "threshold_selection": selection,
            "operating_points": points,
            "val": clean["val"],
            "test": clean["test"],
            "attack": attack,
        }
        write_result(out_path, payload)
        print(f"  test recall={clean['test']['recall']:.4f} "
              f"cost/1k={clean['test']['cost_per_1k']:.2f} "
              f"ASR={attack['asr_detected']:.4f}", flush=True)

    if "clean" not in payload or args.force:
        clean_selection = metrics.select_threshold_min_cost(
            y_val, clean_lgbm.score(prepared.X("val")), val_amounts, cost_model
        )
        clean_threshold = float(clean_selection["threshold"])
        clean_points = build_points(clean_lgbm, clean_selection)
        clean_metrics = _clean_metrics(
            clean_lgbm, prepared, clean_threshold, cost_model, fpr_points
        )
        print("attacking clean LightGBM adaptively ...", flush=True)
        clean_attack = _adaptive_asr(
            prepared, clean_lgbm, clean_threshold, threat_cfg, seed=seed,
            samples=attack_samples, budget=budget, workers=workers,
            operating_points=threshold_map(clean_points),
        )
        merge_attack_points(clean_points, clean_attack["asr_by_operating_point"])
        payload["clean"] = {
            "threshold": clean_threshold,
            "threshold_selection": clean_selection,
            "operating_points": clean_points,
            "val": clean_metrics["val"],
            "test": clean_metrics["test"],
            "attack": clean_attack,
        }
        write_result(out_path, payload)

    payload["complete"] = True
    write_result(out_path, payload)
    print(f"wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
