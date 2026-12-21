#!/usr/bin/env python
"""Train every detector, save artifacts + manifests, calibrate the ensemble."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ghostwire.config import load_config
from ghostwire.eval.metrics import safe_pr_auc, safe_roc_auc
from ghostwire.experiment import (
    array_fingerprint,
    describe_split,
    load_prepared,
    output_paths,
    subsample_keep_frauds,
)
from ghostwire.models import (
    AutoencoderDetector,
    Detector,
    EnsembleDetector,
    IsolationForestDetector,
    LGBMDetector,
    MLPDetector,
)
from ghostwire.models.store import save_detector
from ghostwire.paths import ensure_dir
from ghostwire.seeding import set_global_seed


def build_detectors(models_cfg: dict[str, Any], seed: int) -> dict[str, Detector]:
    """Instantiate the detectors with their YAML hyperparameters."""
    return {
        "lgbm": LGBMDetector(models_cfg["lgbm"], seed=seed),
        "mlp": MLPDetector(models_cfg["mlp"], seed=seed),
        "autoencoder": AutoencoderDetector(models_cfg["autoencoder"], seed=seed),
        "isolation_forest": IsolationForestDetector(models_cfg["isolation_forest"], seed=seed),
    }


def _metrics(detector: Detector, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
    scores = detector.score(X)
    return {
        "val_pr_auc": safe_pr_auc(y, scores),
        "val_roc_auc": safe_roc_auc(y, scores),
    }


def main(argv: list[str] | None = None) -> int:
    """Train and persist all detectors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/models.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--synthetic", action="store_true", help="CI fixture only")
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)

    models_cfg = load_config(args.config)
    data_cfg = load_config(args.data_config)
    seed = int(models_cfg.get("seed", 1337))
    set_global_seed(seed)

    prepared = load_prepared(data_cfg, synthetic=args.synthetic)
    results_dir, models_dir = output_paths(data_cfg, synthetic=args.synthetic)
    print(f"models -> {models_dir}")
    print(f"results -> {results_dir}")

    X_train, y_train = prepared.X("train"), prepared.y("train")
    X_val, y_val = prepared.X("val"), prepared.y("val")
    print(f"train rows={len(X_train):,} frauds={int(y_train.sum()):,} "
          f"| val rows={len(X_val):,} frauds={int(y_val.sum()):,}")

    training = models_cfg["training"]
    detectors = build_detectors(models_cfg, seed)
    summaries: dict[str, Any] = {}

    common_data = {
        "feature_fingerprint": prepared.provenance()["feature_fingerprint"],
        "raw_sha256": prepared.provenance()["raw_sha256"],
        "window_steps": prepared.history.window,
        "splits": {name: describe_split(prepared, name) for name in ("train", "val", "test")},
        "training_data_hash": array_fingerprint(X_train, y_train),
        "n_features": int(X_train.shape[1]),
    }

    for name in ("lgbm", "mlp", "autoencoder", "isolation_forest"):
        config = models_cfg[name]
        cap = {
            "lgbm": None,
            "mlp": training["mlp_max_rows"],
            "autoencoder": training["autoencoder_max_rows"],
            "isolation_forest": training["iforest_max_rows"],
        }[name]
        X_fit, y_fit = subsample_keep_frauds(X_train, y_train, cap)
        started = time.perf_counter()
        detector = detectors[name].fit(X_fit, y_fit)
        elapsed = time.perf_counter() - started
        metrics = _metrics(detector, X_val, y_val)
        manifest = save_detector(
            detector,
            name,
            config=config,
            data={
                **common_data,
                "fit_rows": int(len(X_fit)),
                "fit_frauds": int(y_fit.sum()),
                "fit_data_hash": array_fingerprint(X_fit, y_fit),
            },
            metrics=metrics,
            extra={name: detector.as_dict()},
            models_dir=models_dir,
        )
        summaries[name] = {
            "artifact_sha256": manifest.artifact_sha256,
            "artifact_bytes": manifest.artifact_bytes,
            "fit_seconds": round(elapsed, 3),
            "fit_rows": int(len(X_fit)),
            "fit_frauds": int(y_fit.sum()),
            **metrics,
        }
        print(f"  {name:<17} pr_auc={metrics['val_pr_auc']:.4f} "
              f"roc_auc={metrics['val_roc_auc']:.4f} ({elapsed:.1f}s)")

    # Ensemble: calibrate member percentile references on legitimate *training*
    # rows only, so the validation split stays clean for threshold selection.
    X_calib, y_calib = subsample_keep_frauds(
        X_train, y_train, int(models_cfg["training"]["ensemble_subsample_rows"])
    )
    ensemble = EnsembleDetector(
        {name: detectors[name] for name in ("lgbm", "mlp", "autoencoder", "isolation_forest")},
        models_cfg["ensemble"]["weights"],
        seed=seed,
    ).fit(X_calib, y_calib)
    metrics = _metrics(ensemble, X_val, y_val)
    manifest = save_detector(
        ensemble,
        "ensemble",
        config=models_cfg["ensemble"],
        data={**common_data, "calibration_rows": int(len(X_calib))},
        metrics=metrics,
        extra={"ensemble": ensemble.as_dict()},
        models_dir=models_dir,
    )
    summaries["ensemble"] = {
        "artifact_sha256": manifest.artifact_sha256,
        "artifact_bytes": manifest.artifact_bytes,
        "fit_rows": int(len(X_calib)),
        **metrics,
    }
    print(f"  {'ensemble':<17} pr_auc={metrics['val_pr_auc']:.4f} "
          f"roc_auc={metrics['val_roc_auc']:.4f}")

    ensure_dir(results_dir)
    (Path(results_dir) / "training.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "synthetic": bool(args.synthetic),
                "tag": args.tag,
                "split_summary": prepared.meta["splits"],
                "models": summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
