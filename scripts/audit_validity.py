#!/usr/bin/env python
"""Validity checks: feature importance, ablation, frozen FPR and decision drivers.

All reported 1%-FPR numbers use the recalibrated validation thresholds in
``models_store/thresholds.json``. Retrained ablation models select their threshold
on the validation split at the same 1% FPR. Writes ``results/validity_results.json``.
Every number is measured from the real splits and the trained detectors; nothing
is typed in by hand.
"""

from __future__ import annotations

import argparse
import platform
from datetime import UTC, datetime
from typing import Any

import numpy as np

from ghostwire.config import load_config
from ghostwire.eval import metrics
from ghostwire.experiment import load_prepared, output_paths, subsample_keep_frauds
from ghostwire.features.registry import FEATURE_ORDER
from ghostwire.models.base import Detector
from ghostwire.models.lgbm import LGBMDetector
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

TARGET_FPR = 0.01


def _metrics_at_threshold(
    y_true: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, float]:
    """PR-AUC, ROC-AUC, recall and realised FPR at one fixed threshold."""
    counts = metrics.confusion(y_true, scores, threshold)
    positives = counts["tp"] + counts["fn"]
    alerts = counts["tp"] + counts["fp"]
    return {
        "pr_auc": metrics.safe_pr_auc(y_true, scores),
        "roc_auc": metrics.safe_roc_auc(y_true, scores),
        "recall_at_1pct_fpr": float(counts["tp"] / positives) if positives else float("nan"),
        "realised_fpr": metrics.false_positive_rate(y_true, scores, threshold),
        "precision": float(counts["tp"] / alerts) if alerts else float("nan"),
        "recall": float(counts["tp"] / positives) if positives else float("nan"),
    }


def _lgbm_ablation(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    drop: list[int],
    lgbm_params: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Retrain LightGBM without ``drop`` columns, pick 1% val FPR, score test."""
    keep = [i for i in range(len(FEATURE_ORDER)) if i not in drop]
    model = LGBMDetector(lgbm_params, seed=seed).fit(X_train[:, keep], y_train)
    val_scores = model.score(X_val[:, keep])
    threshold = metrics.threshold_at_fpr(val_scores[y_val == 0], TARGET_FPR)
    test_scores = model.score(X_test[:, keep])
    result = _metrics_at_threshold(y_test, test_scores, threshold)
    return {
        **result,
        "threshold_at_1pct_fpr": float(threshold),
        "threshold_source": "val_1pct_fpr",
        "features_used": len(keep),
    }


def _permutation_drivers(
    detector: Detector,
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_repeats: int = 2,
    seed: int = 1337,
) -> list[dict[str, Any]]:
    """Mean drop in PR-AUC when one feature column is permuted."""
    rng = np.random.default_rng(seed)
    base_scores = detector.score(X)
    base_ap = metrics.safe_pr_auc(y, base_scores)
    rows: list[dict[str, Any]] = []
    for j, name in enumerate(FEATURE_ORDER):
        drops = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            X_perm[:, j] = rng.permutation(X_perm[:, j])
            ap = metrics.safe_pr_auc(y, detector.score(X_perm))
            drops.append(base_ap - ap)
        rows.append({"feature": name, "mean_pr_auc_drop": float(np.mean(drops))})
    rows.sort(key=lambda r: r["mean_pr_auc_drop"], reverse=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    """Run the validity audit and write validity_results.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--models-config", default="configs/models.yaml")
    parser.add_argument("--eval-config", default="configs/eval.yaml")
    add_run_args(parser)
    args = parser.parse_args(argv)

    data_cfg = load_config(args.data_config)
    models_cfg = load_config(args.models_config)
    run_cfg = load_run_config(args.run_config, smoke=args.smoke)
    seed = int(run_cfg.get("seed", data_cfg.get("seed", 1337)))
    validity_cfg = run_cfg.get("validity", {}) or {}
    max_train_rows = int(validity_cfg.get("max_train_rows", 0)) or None

    results_dir, models_dir = output_paths(data_cfg, synthetic=False)
    thresholds = load_thresholds(models_dir)
    threshold_values = {name: float(value) for name, value in thresholds.thresholds.items()}
    title = "validity"
    signature = make_signature(
        title,
        seed=seed,
        max_train_rows=max_train_rows,
        thresholds=threshold_values,
        version=2,
    )
    out_path = results_dir / "validity_results.json"
    existing, complete = load_resumable(out_path, signature)
    if complete and not args.force:
        print(f"[{title}] skip: {out_path} already complete for this config", flush=True)
        return 0

    set_global_seed(seed)
    prepared = load_prepared(data_cfg, synthetic=False)
    detectors = load_all(models_dir)
    lgbm: LGBMDetector = detectors["lgbm"]  # type: ignore[assignment]

    X_train_full, y_train_full = prepared.X("train"), prepared.y("train")
    if max_train_rows is not None and len(y_train_full) > max_train_rows:
        X_train, y_train = subsample_keep_frauds(
            X_train_full, y_train_full, max_train_rows
        )
        print(
            f"validity train subsample: {len(y_train):,} rows of {len(y_train_full):,} "
            f"(max_train_rows={max_train_rows:,})",
            flush=True,
        )
    else:
        X_train, y_train = X_train_full, y_train_full
    X_val, y_val = prepared.X("val"), prepared.y("val")
    X_test, y_test = prepared.X("test"), prepared.y("test")

    baseline_threshold = float(thresholds["lgbm"])
    baseline_scores = lgbm.score(X_test)
    baseline = {
        **_metrics_at_threshold(y_test, baseline_scores, baseline_threshold),
        "threshold_at_1pct_fpr": baseline_threshold,
        "threshold_source": "thresholds.json (validation 1% FPR)",
    }

    importance_split = lgbm.model.booster_.feature_importance("split")
    importance_gain = lgbm.model.booster_.feature_importance("gain")
    importance = sorted(
        [
            {
                "feature": name,
                "split": int(importance_split[i]),
                "gain": float(importance_gain[i]),
            }
            for i, name in enumerate(FEATURE_ORDER)
        ],
        key=lambda row: row["gain"],
        reverse=True,
    )

    top5 = [row["feature"] for row in importance[:5]]
    print(f"baseline test PR-AUC={baseline['pr_auc']:.4f} "
          f"recall@1%FPR={baseline['recall_at_1pct_fpr']:.4f} "
          f"(threshold from thresholds.json={baseline_threshold:.6g})", flush=True)
    print(f"top-5 by gain: {top5}", flush=True)

    payload: dict[str, Any] = existing if existing is not None else {}
    payload.update(
        {
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "host": {"python": platform.python_version(), "platform": platform.platform()},
            "dataset": data_cfg["dataset"]["name"],
            "seed": seed,
            "n_train_rows": int(len(y_train)),
            "n_test_rows": int(len(y_test)),
            "threshold_source": "models_store/thresholds.json",
            "thresholds": threshold_values,
            "operating_points": {
                "val_fprs": [TARGET_FPR],
                "source": "models_store/thresholds.json (validation 1% FPR)",
            },
            "config": {
                "max_train_rows": max_train_rows,
                "target_fpr": TARGET_FPR,
                "smoke": bool(run_cfg.get("smoke")),
            },
            "run_signature": signature,
            "complete": False,
        }
    )

    # Inference-time nulling of the top feature on the existing model.
    top_index = FEATURE_ORDER.index(top5[0])
    X_null = X_test.copy()
    X_null[:, top_index] = 0.0
    null_scores = lgbm.score(X_null)
    top_nulled = {
        "feature": top5[0],
        **_metrics_at_threshold(y_test, null_scores, baseline_threshold),
        "threshold": baseline_threshold,
        "threshold_source": "thresholds.json (validation 1% FPR)",
    }
    payload["baseline_lgbm"] = baseline
    payload["feature_importance_lgbm"] = importance
    payload["top_feature_nulled_at_inference"] = top_nulled
    write_result(out_path, payload)

    ablations: list[dict[str, Any]] = []
    for rank, name in enumerate(top5, start=1):
        print(f"ablation {rank}/5: retraining without {name} ...", flush=True)
        record = _lgbm_ablation(
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test,
            [FEATURE_ORDER.index(name)],
            models_cfg["lgbm"],
            seed,
        )
        record["feature"] = name
        record["delta_pr_auc_vs_baseline"] = record["pr_auc"] - baseline["pr_auc"]
        record["delta_recall_at_1pct_fpr_vs_baseline"] = (
            record["recall_at_1pct_fpr"] - baseline["recall_at_1pct_fpr"]
        )
        ablations.append(record)
        payload["top5_retrain_ablations"] = ablations
        write_result(out_path, payload)
        print(
            f"  PR-AUC={record['pr_auc']:.4f} "
            f"recall@1%FPR={record['recall_at_1pct_fpr']:.4f}",
            flush=True,
        )

    # Frozen-threshold FPR and decision drivers for every detector.
    rng = np.random.default_rng(seed)
    fraud_idx = np.flatnonzero(y_test == 1)
    legit_idx = np.flatnonzero(y_test == 0)
    sample_legit = rng.choice(legit_idx, size=min(8000, legit_idx.size), replace=False)
    sample_idx = np.sort(np.concatenate([fraud_idx, sample_legit]))
    X_sample, y_sample = X_test[sample_idx], y_test[sample_idx]

    model_diagnostics: dict[str, Any] = {}
    for name, detector in detectors.items():
        threshold = float(thresholds[name])
        drivers = _permutation_drivers(detector, X_sample, y_sample, seed=seed)
        scores = detector.score(X_test)
        at_threshold = _metrics_at_threshold(y_test, scores, threshold)
        record: dict[str, Any] = {
            "fpr_at_frozen_threshold": at_threshold["realised_fpr"],
            "fpr_at_threshold": at_threshold["realised_fpr"],
            "threshold": threshold,
            "threshold_source": "thresholds.json (validation 1% FPR)",
            "test_recall": at_threshold["recall"],
            "test_precision": at_threshold["precision"],
            "test_pr_auc": at_threshold["pr_auc"],
            "top_drivers": drivers[:8],
        }
        if name == "autoencoder":
            # Per-feature reconstruction error on frauds vs legitimate rows.
            import torch

            with torch.no_grad():
                tensor = torch.from_numpy(detector.scaler.transform(X_sample))
                recon = detector.net(tensor)
                error = ((recon - tensor) ** 2).numpy()
            fraud_mask = y_sample == 1
            per_feature = [
                {
                    "feature": FEATURE_ORDER[j],
                    "mean_error_fraud": float(error[fraud_mask, j].mean()),
                    "mean_error_legit": float(error[~fraud_mask, j].mean()),
                }
                for j in range(len(FEATURE_ORDER))
            ]
            per_feature.sort(
                key=lambda row: row["mean_error_fraud"] - row["mean_error_legit"],
                reverse=True,
            )
            record["reconstruction_error_by_feature"] = per_feature
        model_diagnostics[name] = record
        print(
            f"  {name}: FPR at 1%-FPR threshold={record['fpr_at_frozen_threshold']:.4f} "
            f"top driver={drivers[0]['feature']}",
            flush=True,
        )

    payload["model_diagnostics"] = model_diagnostics
    payload["complete"] = True
    write_result(out_path, payload)
    print(f"wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
