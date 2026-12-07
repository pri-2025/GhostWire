#!/usr/bin/env python
"""Build (and cache) the causal feature store."""

from __future__ import annotations

import argparse

from ghostwire.config import load_config
from ghostwire.experiment import load_prepared
from ghostwire.features.registry import FEATURE_ORDER, MUTABLE_FEATURES


def main(argv: list[str] | None = None) -> int:
    """Build features and print a short summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    prepared = load_prepared(cfg, synthetic=args.synthetic)
    print(f"rows={len(prepared.features):,} features={len(FEATURE_ORDER)}")
    print("splits:")
    for name, stats in prepared.meta["splits"].items():
        print(
            f"  {name:<5} rows={stats['rows']:>9,} frauds={stats['frauds']:>6,} "
            f"steps={stats['step_min']}..{stats['step_max']}"
        )
    print(f"attacker-mutable features: {len(MUTABLE_FEATURES)}/{len(FEATURE_ORDER)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
