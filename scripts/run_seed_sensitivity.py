#!/usr/bin/env python
"""Repeat the attack suite with several seeds and report mean and 95% CI per ASR.

White-box attacks use the seed for torch; the black-box attack uses the seed for
NumPy/ART. All seeds attack the same deterministic test-fraud sample and the same
frozen models, so differences are seed noise only.
"""

from __future__ import annotations

import argparse
import math
import platform
from datetime import UTC, datetime
from typing import Any

import torch
from run_utility_attack import TARGET_ORDER, run_blackbox, run_whitebox
from scipy import stats

from ghostwire.config import load_config
from ghostwire.experiment import load_prepared, output_paths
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


def _mean_ci(values: list[float]) -> dict[str, Any]:
    """Mean, standard deviation and 95% t-interval across seeds."""
    clean = [float(v) for v in values if not math.isnan(float(v))]
    n = len(clean)
    mean = sum(clean) / n if n else float("nan")
    if n > 1:
        sd = math.sqrt(sum((v - mean) ** 2 for v in clean) / (n - 1))
        half = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
        ci_low = mean - half
        ci_high = mean + half
        # A 95% interval for a proportion cannot leave [0, 1].
        if 0.0 <= mean <= 1.0:
            ci_low = max(0.0, ci_low)
            ci_high = min(1.0, ci_high)
    else:
        sd = 0.0
        ci_low = float("nan")
        ci_high = float("nan")
    return {
        "mean": mean,
        "std": sd,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "n_seeds": n,
        "values": clean,
    }


def _aggregate(per_seed: dict[str, Any]) -> dict[str, Any]:
    """Recompute the per-point mean and CI from the per-seed records."""
    collected: dict[str, dict[str, list[float]]] = {}
    for record in per_seed.values():
        for target, points in record["targets"].items():
            for point in points:
                key = f"{target}|{point['attack']}|{point['budget']}"
                collected.setdefault(key, {}).setdefault("asr_detected", []).append(
                    float(point["asr_detected"])
                )
                collected[key].setdefault("asr_all", []).append(float(point["asr_all"]))
    return {
        key: {
            "target": key.split("|")[0],
            "attack": key.split("|")[1],
            "budget": key.split("|", 2)[2],
            "asr_detected": _mean_ci(values["asr_detected"]),
            "asr_all": _mean_ci(values["asr_all"]),
        }
        for key, values in collected.items()
    }


def main(argv: list[str] | None = None) -> int:
    """Run the suite for each seed and write seed_sensitivity_results.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--threat-config", default="configs/threat_model.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--budgets", type=int, nargs="+", default=None)
    parser.add_argument("--workers", type=int, default=None)
    add_run_args(parser)
    args = parser.parse_args(argv)

    run_cfg = load_run_config(args.run_config, smoke=args.smoke)
    data_cfg = load_config(args.data_config)
    threat_cfg = load_config(args.threat_config)
    seeds = [
        int(seed)
        for seed in (
            args.seeds if args.seeds is not None else run_cfg["seeds"]["seed_sensitivity"]
        )
    ]
    samples = int(args.samples if args.samples is not None else run_cfg["n_fraud_samples"])
    budgets = [
        int(b) for b in (args.budgets if args.budgets is not None else [run_cfg["hsj_budget"]])
    ]
    workers = int(args.workers if args.workers is not None else run_cfg.get("workers", 1))
    title = "seed_sensitivity"
    signature = make_signature(title, seeds=seeds, samples=samples, budgets=budgets)

    results_dir, models_dir = output_paths(data_cfg, synthetic=False)
    out_path = results_dir / "seed_sensitivity_results.json"
    existing, complete = load_resumable(out_path, signature)
    if complete and not args.force:
        print(f"[{title}] skip: {out_path} already complete for this config", flush=True)
        return 0

    prepared = load_prepared(data_cfg, synthetic=False)
    detectors = load_all(models_dir)
    thresholds = load_thresholds(models_dir)
    max_samples = samples or None

    payload: dict[str, Any] = existing if existing is not None else {}
    payload.update(
        {
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "host": {"python": platform.python_version(), "platform": platform.platform()},
            "dataset": data_cfg["dataset"]["name"],
            "seeds": seeds,
            "samples": samples,
            "query_budgets": budgets,
            "workers": workers,
            "run_signature": signature,
            "complete": False,
        }
    )
    per_seed: dict[str, Any] = payload.setdefault("per_seed", {})
    for seed in seeds:
        if str(seed) in per_seed and not args.force:
            print(f"[seed={seed}] already recorded; continuing", flush=True)
            continue
        set_global_seed(int(seed))
        torch.manual_seed(int(seed))
        print(f"[seed={seed}] white-box ...", flush=True)
        whitebox = run_whitebox(
            prepared, detectors, thresholds, threat_cfg, seed=int(seed), max_samples=max_samples
        )
        print(f"[seed={seed}] black-box ...", flush=True)
        blackbox = run_blackbox(
            prepared,
            detectors,
            thresholds,
            threat_cfg,
            seed=int(seed),
            max_samples=max_samples,
            budgets=budgets,
            workers=workers,
        )
        seed_points: dict[str, list[dict[str, Any]]] = {}
        for target in TARGET_ORDER:
            seed_points[target] = whitebox["points"][target] + blackbox["points"][target]
        per_seed[str(seed)] = {
            "n_fraud": whitebox["n_fraud"],
            "targets": seed_points,
            "blackbox_diagnostics": blackbox["diagnostics"],
        }
        payload["aggregate"] = _aggregate(per_seed)
        write_result(out_path, payload)
        print(f"[seed={seed}] recorded", flush=True)

    payload["aggregate"] = _aggregate(per_seed)
    payload["complete"] = True
    write_result(out_path, payload)
    print(f"wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
