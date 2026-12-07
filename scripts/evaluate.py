#!/usr/bin/env python
"""Frozen-threshold baseline evaluation on the test split."""

from __future__ import annotations

import argparse

from ghostwire.config import load_config
from ghostwire.eval.harness import run_baseline
from ghostwire.experiment import load_prepared, output_paths
from ghostwire.models.store import load_all
from ghostwire.seeding import set_global_seed


def main(argv: list[str] | None = None) -> int:
    """Evaluate detectors and write results/baseline_metrics.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/eval.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args(argv)

    eval_cfg = load_config(args.config)
    data_cfg = load_config(args.data_config)
    seed = int(eval_cfg.get("seed", data_cfg.get("seed", 1337)))
    set_global_seed(seed)

    prepared = load_prepared(data_cfg, synthetic=args.synthetic)
    results_dir, models_dir = output_paths(data_cfg, synthetic=args.synthetic)
    detectors = load_all(models_dir)
    print(f"loaded detectors: {sorted(detectors)}")

    payload = run_baseline(
        prepared,
        detectors,
        eval_cfg,
        results_dir=results_dir,
        models_dir=models_dir,
        dataset_name="synthetic-ci-fixture" if args.synthetic else data_cfg["dataset"]["name"],
        extra={"synthetic": bool(args.synthetic), "seed": seed},
    )
    for name, record in payload["detectors"].items():
        test = record["test"]
        print(
            f"  {name:<17} test pr_auc={test['pr_auc']:.4f} "
            f"roc_auc={test['roc_auc']:.4f} recall@1%fpr="
            f"{test['recall_at_fpr']['0.01']['recall']:.4f}"
        )
    print(f"wrote {results_dir / 'baseline_metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
