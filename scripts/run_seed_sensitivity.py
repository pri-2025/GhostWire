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
from ghostwire.eval.plots import save_json
from ghostwire.experiment import load_prepared, output_paths
from ghostwire.models.registry import git_commit
from ghostwire.models.store import load_all, load_thresholds
from ghostwire.seeding import set_global_seed


def _mean_ci(values: list[float]) -> dict[str, Any]:
    """Mean, standard deviation and 95% t-interval across seeds."""
    clean = [float(v) for v in values if not math.isnan(float(v))]
    n = len(clean)
    mean = sum(clean) / n if n else float("nan")
    if n > 1:
        sd = math.sqrt(sum((v - mean) ** 2 for v in clean) / (n - 1))
        half = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
    else:
        sd = 0.0
        half = float("nan")
    ci_low = mean - half if n > 1 else float("nan")
    ci_high = mean + half if n > 1 else float("nan")
    # For proportion/ASR metrics bounded in [0,1], clip CI to valid range
    if 0 <= mean <= 1:
        ci_low = max(0.0, min(1.0, ci_low))
        ci_high = max(0.0, min(1.0, ci_high))
    return {
        "mean": mean,
        "std": sd,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "n_seeds": n,
        "values": clean,
    }


def main(argv: list[str] | None = None) -> int:
    """Run the suite for each seed and write seed_sensitivity_results.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--threat-config", default="configs/threat_model.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1337, 2027, 42])
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--budgets", type=int, nargs="+", default=[25, 50])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)

    data_cfg = load_config(args.data_config)
    threat_cfg = load_config(args.threat_config)
    prepared = load_prepared(data_cfg, synthetic=False)
    results_dir, models_dir = output_paths(data_cfg, synthetic=False)
    detectors = load_all(models_dir)
    thresholds = load_thresholds(models_dir)
    max_samples = args.samples or None

    per_seed: dict[str, Any] = {}
    collected: dict[str, dict[str, list[float]]] = {}
    for seed in args.seeds:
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
            budgets=args.budgets,
            workers=int(args.workers),
        )
        seed_points: dict[str, list[dict[str, Any]]] = {}
        for target in TARGET_ORDER:
            points = whitebox["points"][target] + blackbox["points"][target]
            seed_points[target] = points
            for point in points:
                key = f"{target}|{point['attack']}|{point['budget']}"
                collected.setdefault(key, {}).setdefault("asr_detected", []).append(
                    float(point["asr_detected"])
                )
                collected[key].setdefault("asr_all", []).append(float(point["asr_all"]))
        per_seed[str(seed)] = {
            "n_fraud": whitebox["n_fraud"],
            "targets": seed_points,
            "blackbox_diagnostics": blackbox["diagnostics"],
        }

    aggregate = {
        key: {
            "target": key.split("|")[0],
            "attack": key.split("|")[1],
            "budget": key.split("|", 2)[2],
            "asr_detected": _mean_ci(values["asr_detected"]),
            "asr_all": _mean_ci(values["asr_all"]),
        }
        for key, values in collected.items()
    }

    payload: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "host": {"python": platform.python_version(), "platform": platform.platform()},
        "dataset": data_cfg["dataset"]["name"],
        "seeds": [int(s) for s in args.seeds],
        "samples": args.samples,
        "query_budgets": list(args.budgets),
        "workers": int(args.workers),
        "per_seed": per_seed,
        "aggregate": aggregate,
    }
    save_json(payload, results_dir / "seed_sensitivity_results.json")
    print(f"wrote {results_dir / 'seed_sensitivity_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
