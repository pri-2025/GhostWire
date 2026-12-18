#!/usr/bin/env python
"""Run the adversarial attack suite against the frozen detectors."""

from __future__ import annotations

import argparse

from ghostwire.attacks.runner import run_attacks
from ghostwire.config import load_config
from ghostwire.experiment import load_prepared, output_paths
from ghostwire.models.store import load_all, load_thresholds
from ghostwire.seeding import set_global_seed


def main(argv: list[str] | None = None) -> int:
    """Craft attacks, evaluate ASR and write results/attack_results.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/threat_model.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument(
        "--blackbox-samples",
        type=int,
        default=0,
        help="cap the black-box fraud sample (0 = all test frauds, the published setting)",
    )
    parser.add_argument(
        "--blackbox-workers",
        type=int,
        default=1,
        help="threads used for the per-sample black-box attack loop",
    )
    args = parser.parse_args(argv)

    threat_cfg = load_config(args.config)
    data_cfg = load_config(args.data_config)
    seed = int(data_cfg.get("seed", 1337))
    set_global_seed(seed)

    prepared = load_prepared(data_cfg, synthetic=args.synthetic)
    results_dir, models_dir = output_paths(data_cfg, synthetic=args.synthetic)
    detectors = load_all(models_dir)
    thresholds = load_thresholds(models_dir)

    payload = run_attacks(
        prepared,
        detectors,
        thresholds,
        threat_cfg,
        results_dir=results_dir,
        seed=seed,
        dataset_name="synthetic-ci-fixture" if args.synthetic else data_cfg["dataset"]["name"],
        blackbox_max_samples=args.blackbox_samples or None,
        blackbox_workers=args.blackbox_workers,
    )
    for target, record in payload["targets"].items():
        best = max(
            record["points"],
            key=lambda p: p["asr_detected"] if p["asr_detected"] == p["asr_detected"] else -1.0,
        )
        print(
            f"  {target:<17} worst-case ASR={best['asr_detected']:.3f} "
            f"({best['attack']}, {best['budget']})"
        )
    print(f"wrote {results_dir / 'attack_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
