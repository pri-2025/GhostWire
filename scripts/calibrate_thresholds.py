#!/usr/bin/env python
"""Calibrate per-detector thresholds at a fixed validation false-positive rate.

The target FPR comes from ``calibration.target_fpr`` in the run config
(``configs/phase2_run.yaml``). Every loaded detector is scored on the validation
split; its threshold is the score that flags ``target_fpr`` of legitimate
validation rows. The result is written to ``models_store/thresholds.json``.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from typing import Any

from ghostwire.config import load_config
from ghostwire.eval import metrics
from ghostwire.experiment import load_prepared, output_paths
from ghostwire.models.registry import git_commit
from ghostwire.models.store import MODEL_NAMES, THRESHOLDS_FILE, load_all, store_root
from ghostwire.phase2 import (
    add_run_args,
    load_resumable,
    load_run_config,
    make_signature,
    write_result,
)
from ghostwire.seeding import set_global_seed


def main(argv: list[str] | None = None) -> int:
    """Compute thresholds at the configured FPR and write thresholds.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", default="configs/data.yaml")
    add_run_args(parser)
    args = parser.parse_args(argv)

    run_cfg = load_run_config(args.run_config, smoke=args.smoke)
    data_cfg = load_config(args.data_config)
    target_fpr = float(run_cfg["calibration"]["target_fpr"])
    seed = int(run_cfg.get("seed", data_cfg.get("seed", 1337)))
    title = "calibrate_thresholds"
    signature = make_signature(title, target_fpr=target_fpr)

    _, models_dir = output_paths(data_cfg, synthetic=False)
    out_path = store_root(models_dir) / THRESHOLDS_FILE
    if not args.force:
        _, complete = load_resumable(out_path, signature)
        if complete:
            print(
                f"[{title}] skip: {out_path} already calibrated at "
                f"target_fpr={target_fpr}",
                flush=True,
            )
            return 0

    set_global_seed(seed)
    prepared = load_prepared(data_cfg, synthetic=False)
    detectors = load_all(models_dir)
    X_val = prepared.X("val")
    y_val = prepared.y("val")

    thresholds: dict[str, float] = {}
    per_model: dict[str, Any] = {}
    for name in MODEL_NAMES:
        if name not in detectors:
            continue
        scores = detectors[name].score(X_val)
        legit = scores[y_val == 0]
        fraud = scores[y_val == 1]
        threshold = metrics.threshold_at_fpr(legit, target_fpr)
        thresholds[name] = threshold
        record = {
            "threshold": threshold,
            "target_fpr": target_fpr,
            "realised_val_fpr": float((legit >= threshold).mean()),
            "val_recall": float((fraud >= threshold).mean()) if fraud.size else float("nan"),
        }
        per_model[name] = record
        print(
            f"  {name:<17} threshold={threshold:.6g} "
            f"val_fpr={record['realised_val_fpr']:.4f} "
            f"val_recall={record['val_recall']:.4f}",
            flush=True,
        )

    payload: dict[str, Any] = {
        "thresholds": thresholds,
        "metadata": {
            "fit_split": "val",
            "strategy": "fixed_fpr",
            "target_fpr": target_fpr,
            "per_model": per_model,
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "run_signature": signature,
            "complete": True,
        },
    }
    write_result(out_path, payload)
    print(f"wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
