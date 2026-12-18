#!/usr/bin/env python
"""Validity checks: feature importance, ablation, frozen FPR and decision drivers.

Writes ``results/validity_results.json``. Every number is measured from the real
splits and the trained detectors; nothing is typed in by hand.
"""

from __future__ import annotations

import argparse
import platform
from datetime import UTC, datetime
from typing import Any

import numpy as np

from ghostwire.config import load_config
from ghostwire.eval import metrics
from ghostwire.eval.plots import save_json
from ghostwire.experiment import load_prepared, output_paths
from ghostwire.features.registry import FEATURE_ORDER
from ghostwire.models.base import Detector
from ghostwire.models.lgbm import LGBMDetector
from ghostwire.models.registry import git_commit
from ghostwire.models.store import load_all
from ghostwire.seeding import set_global_seed


def _recall_at_1pct(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    return metrics.recall_at_fpr(y_true, scores, 0.01)


def _lgbm_ablation(
    prepared: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    drop: list[int],
    lgbm_params: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Retrain LightGBM without ``drop`` columns and score the test split."""
    keep = [i for i in range(len(FEATURE_ORDER)) if i not in drop]
    model = LGBMDetector(lgbm_params, seed=seed).fit(X_train[:, keep], y_train)
    scores = model.score(X_test[:, keep])
    r = _recall_at_1pct(y_test, scores)
    return {
        "pr_auc": metrics.safe_pr_auc(y_test, scores),
        "roc_auc": metrics.safe_roc_auc(y_test, scores),
        "recall_at_1pct_fpr": r["recall"],
        "threshold_at_1pct_fpr": r["threshold"],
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
    args = parser.parse_args(argv)

    data_cfg = load_config(args.data_config)
    models_cfg = load_config(args.models_config)
    seed = int(data_cfg.get("seed", 1337))
    set_global_seed(seed)

    prepared = load_prepared(data_cfg, synthetic=False)
    results_dir, models_dir = output_paths(data_cfg, synthetic=False)
    detectors = load_all(models_dir)
    lgbm: LGBMDetector = detectors["lgbm"]  # type: ignore[assignment]

    X_train, y_train = prepared.X("train"), prepared.y("train")
    X_test, y_test = prepared.X("test"), prepared.y("test")

    baseline_scores = lgbm.score(X_test)
    baseline_r = _recall_at_1pct(y_test, baseline_scores)
    baseline = {
        "pr_auc": metrics.safe_pr_auc(y_test, baseline_scores),
        "roc_auc": metrics.safe_roc_auc(y_test, baseline_scores),
        "recall_at_1pct_fpr": baseline_r["recall"],
        "threshold_at_1pct_fpr": baseline_r["threshold"],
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
          f"recall@1%FPR={baseline['recall_at_1pct_fpr']:.4f}", flush=True)
    print(f"top-5 by gain: {top5}", flush=True)

    # Inference-time nulling of the top feature on the existing model.
    top_index = FEATURE_ORDER.index(top5[0])
    X_null = X_test.copy()
    X_null[:, top_index] = 0.0
    null_scores = lgbm.score(X_null)
    null_r = _recall_at_1pct(y_test, null_scores)
    top_nulled = {
        "feature": top5[0],
        "pr_auc": metrics.safe_pr_auc(y_test, null_scores),
        "roc_auc": metrics.safe_roc_auc(y_test, null_scores),
        "recall_at_1pct_fpr": null_r["recall"],
    }

    ablations: list[dict[str, Any]] = []
    for rank, name in enumerate(top5, start=1):
        print(f"ablation {rank}/5: retraining without {name} ...", flush=True)
        record = _lgbm_ablation(
            prepared,
            X_train,
            y_train,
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
        print(
            f"  PR-AUC={record['pr_auc']:.4f} "
            f"recall@1%FPR={record['recall_at_1pct_fpr']:.4f}",
            flush=True,
        )

    # A3: frozen-threshold FPR and decision drivers for every detector.
    baseline_json = __import__("json").loads(
        (results_dir / "baseline_metrics.json").read_text(encoding="utf-8")
    )
    rng = np.random.default_rng(seed)
    fraud_idx = np.flatnonzero(y_test == 1)
    legit_idx = np.flatnonzero(y_test == 0)
    sample_legit = rng.choice(legit_idx, size=min(8000, legit_idx.size), replace=False)
    sample_idx = np.sort(np.concatenate([fraud_idx, sample_legit]))
    X_sample, y_sample = X_test[sample_idx], y_test[sample_idx]

    model_diagnostics: dict[str, Any] = {}
    for name, detector in detectors.items():
        frozen = baseline_json["detectors"][name]
        drivers = _permutation_drivers(detector, X_sample, y_sample, seed=seed)
        test = frozen["test"]
        record: dict[str, Any] = {
            "fpr_at_frozen_threshold": test["realised_fpr"],
            "threshold": frozen["threshold"]["value"],
            "test_recall": test["recall"],
            "test_precision": test["precision"],
            "test_pr_auc": test["pr_auc"],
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
            f"  {name}: frozen FPR={record['fpr_at_frozen_threshold']:.4f} "
            f"top driver={drivers[0]['feature']}",
            flush=True,
        )

    payload: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "host": {"python": platform.python_version(), "platform": platform.platform()},
        "dataset": data_cfg["dataset"]["name"],
        "seed": seed,
        "n_train_rows": int(len(y_train)),
        "n_test_rows": int(len(y_test)),
        "baseline_lgbm": baseline,
        "feature_importance_lgbm": importance,
        "top_feature_nulled_at_inference": top_nulled,
        "top5_retrain_ablations": ablations,
        "model_diagnostics": model_diagnostics,
    }
    save_json(payload, results_dir / "validity_results.json")
    print(f"wrote {results_dir / 'validity_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
