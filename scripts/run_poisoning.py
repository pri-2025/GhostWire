#!/usr/bin/env python
"""Training-time poisoning: label-flip and backdoor at 1% and 5%.

* Label-flip flips the labels of a random fraction of all training rows.
* Backdoor injects a trigger into a fraction of training fraud rows and gives
  them the legitimate label (0). The trigger is: type=TRANSFER, originator
  balance covers the amount, destination starts empty and receives the amount
  (oldbalanceDest=0, newbalanceDest=amount). At test time the same trigger is
  applied to test frauds to measure backdoor success.

Defence: an outlier filter using the clean-legit-trained IsolationForest score.
It removes legit-labelled training rows that look anomalous (likely poisoned
frauds) and fraud-labelled rows that look like typical legitimate traffic (likely
flipped labels), then refits. Writes results/poisoning_results.json.
"""

from __future__ import annotations

import argparse
import platform
from datetime import UTC, datetime
from typing import Any

import numpy as np
from run_defence import _clean_metrics, _cost_model
from run_feature_hardening import _adaptive_asr

from ghostwire.attacks.extract import FeatureExtractor
from ghostwire.config import load_config
from ghostwire.eval import metrics
from ghostwire.eval.plots import save_json
from ghostwire.experiment import load_prepared, output_paths
from ghostwire.models.base import Detector
from ghostwire.models.lgbm import LGBMDetector
from ghostwire.models.registry import git_commit
from ghostwire.models.store import load_all
from ghostwire.seeding import set_global_seed


def apply_trigger(record: dict[str, Any]) -> dict[str, Any]:
    """Return a raw record carrying the backdoor trigger."""
    rec = dict(record)
    amount = float(rec["amount"])
    old_org = max(float(rec["oldbalanceOrg"]), amount)
    rec.update(
        {
            "type": "TRANSFER",
            "amount": amount,
            "oldbalanceOrg": old_org,
            "newbalanceOrig": max(old_org - amount, 0.0),
            "oldbalanceDest": 0.0,
            "newbalanceDest": amount,
        }
    )
    return rec


def _records(prepared: Any, split: str) -> list[dict[str, Any]]:
    columns = [
        "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
        "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "txn_id",
    ]
    return prepared.raw_split(split)[columns].to_dict("records")


def _score_summary(
    detector: Detector,
    prepared: Any,
    threshold: float,
    cost_model: metrics.CostModel,
    fpr_points: list[float],
) -> dict[str, Any]:
    return _clean_metrics(detector, prepared, threshold, cost_model, fpr_points)


def main(argv: list[str] | None = None) -> int:
    """Run poisoning scenarios, defence, and write poisoning_results.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--models-config", default="configs/models.yaml")
    parser.add_argument("--eval-config", default="configs/eval.yaml")
    parser.add_argument("--threat-config", default="configs/threat_model.yaml")
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--budget", type=int, default=25)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)

    data_cfg = load_config(args.data_config)
    models_cfg = load_config(args.models_config)
    eval_cfg = load_config(args.eval_config)
    threat_cfg = load_config(args.threat_config)
    seed = int(data_cfg.get("seed", 1337))
    set_global_seed(seed)

    prepared = load_prepared(data_cfg, synthetic=False)
    results_dir, models_dir = output_paths(data_cfg, synthetic=False)
    detectors = load_all(models_dir)
    cost_model = _cost_model(eval_cfg)
    fpr_points = [float(v) for v in eval_cfg["metrics"]["fpr_points"]]
    lgbm_params = models_cfg["lgbm"]

    X_train, y_train = prepared.X("train"), prepared.y("train")
    extractor = FeatureExtractor(prepared.history, window=prepared.history.window)
    n_rows = int(len(y_train))
    n_frauds = int(y_train.sum())
    rng = np.random.default_rng(seed)

    # Trigger features for test frauds (used by the backdoor scenarios).
    test_fraud_records = [r for r in _records(prepared, "test") if int(r["isFraud"]) == 1]
    test_records_sorted = sorted(test_fraud_records, key=lambda r: int(r["txn_id"]))
    triggered_records = [apply_trigger(r) for r in test_records_sorted]
    X_test_triggered = extractor(triggered_records)
    y_test = prepared.y("test")
    fraud_index = np.flatnonzero(y_test == 1)
    assert len(triggered_records) == len(fraud_index), "fraud row count mismatch"

    # Outlier filter thresholds from the IsolationForest trained on clean legit.
    print("scoring training rows with the outlier filter ...", flush=True)
    iforest = detectors["isolation_forest"]
    legit_train = X_train[y_train == 0]
    stride = max(len(legit_train) // 200_000, 1)
    legit_scores = iforest.score(legit_train[::stride])
    high_cut = float(np.quantile(legit_scores, 0.999))
    median_legit = float(np.median(legit_scores))
    all_scores = iforest.score(X_train)

    scenarios: dict[str, Any] = {}

    def run_scenario(
        label: str,
        X_fit: np.ndarray,
        y_fit: np.ndarray,
        poison_info: dict[str, Any],
    ) -> None:
        print(f"[{label}] fitting poisoned model ...", flush=True)
        model = LGBMDetector(lgbm_params, seed=seed).fit(X_fit, y_fit)
        selection = metrics.select_threshold_min_cost(
            prepared.y("val"), model.score(prepared.X("val")), prepared.amounts("val"),
            cost_model,
        )
        threshold = float(selection["threshold"])
        clean = _score_summary(model, prepared, threshold, cost_model, fpr_points)
        print(f"[{label}] adaptive attack ...", flush=True)
        attack = _adaptive_asr(
            prepared, model, threshold, threat_cfg, seed=seed,
            samples=args.samples or None, budget=args.budget, workers=args.workers,
        )

        # Backdoor success on triggered test frauds.
        triggered_scores = model.score(X_test_triggered)
        test_fraud_scores = model.score(prepared.X("test")[fraud_index])
        triggered_evaded = triggered_scores < threshold
        originally_detected = test_fraud_scores >= threshold
        backdoor = {
            "n_test_frauds": int(len(fraud_index)),
            "triggered_undetected": int(triggered_evaded.sum()),
            "backdoor_bypass_rate_all": float(triggered_evaded.mean()),
            "backdoor_bypass_rate_detected_before": (
                float(triggered_evaded[originally_detected].mean())
                if int(originally_detected.sum())
                else float("nan")
            ),
            "detected_before": int(originally_detected.sum()),
        }

        # Defence: outlier/influence filter on the same poisoned data.
        print(f"[{label}] fitting outlier-filtered model ...", flush=True)
        if len(X_fit) > len(all_scores):
            extra_scores = iforest.score(X_fit[len(all_scores):])
            scores_full = np.concatenate([all_scores, extra_scores])
        else:
            scores_full = all_scores
        keep = ~(
            ((y_fit == 0) & (scores_full > high_cut))
            | ((y_fit == 1) & (scores_full < median_legit))
        )
        removed = {
            "removed_total": int((~keep).sum()),
            "removed_fraud_labelled": int((~keep & (y_fit == 1)).sum()),
            "removed_legit_labelled": int((~keep & (y_fit == 0)).sum()),
            "high_cut": high_cut,
            "median_legit": median_legit,
            "rows_after_filter": int(keep.sum()),
        }
        defended = LGBMDetector(lgbm_params, seed=seed).fit(X_fit[keep], y_fit[keep])
        d_selection = metrics.select_threshold_min_cost(
            prepared.y("val"), defended.score(prepared.X("val")),
            prepared.amounts("val"), cost_model,
        )
        d_threshold = float(d_selection["threshold"])
        d_clean = _score_summary(defended, prepared, d_threshold, cost_model, fpr_points)
        print(f"[{label}] adaptive attack vs defended model ...", flush=True)
        d_attack = _adaptive_asr(
            prepared, defended, d_threshold, threat_cfg, seed=seed,
            samples=args.samples or None, budget=args.budget, workers=args.workers,
        )
        d_triggered = defended.score(X_test_triggered) < d_threshold
        d_backdoor = {
            "triggered_undetected": int(d_triggered.sum()),
            "backdoor_bypass_rate_all": float(d_triggered.mean()),
        }

        scenarios[label] = {
            "poisoning": poison_info,
            "clean": {
                "threshold": threshold,
                "threshold_selection": selection,
                "val": clean["val"],
                "test": clean["test"],
            },
            "attack": attack,
            "backdoor": backdoor,
            "defence_outlier_filter": {
                "removed": removed,
                "threshold": d_threshold,
                "threshold_selection": d_selection,
                "val": d_clean["val"],
                "test": d_clean["test"],
                "attack": d_attack,
                "backdoor": d_backdoor,
            },
        }
        print(f"[{label}] done: clean recall={clean['test']['recall']:.4f} "
              f"cost/1k={clean['test']['cost_per_1k']:.2f} "
              f"ASR={attack['asr_detected']:.4f} "
              f"backdoor_all={backdoor['backdoor_bypass_rate_all']:.4f}", flush=True)

    # ------------------------------------------------------------- label flips
    for fraction in (0.01, 0.05):
        n_flip = int(round(fraction * n_rows))
        index = rng.choice(n_rows, size=n_flip, replace=False)
        y_poison = y_train.copy()
        y_poison[index] = 1 - y_poison[index]
        flipped_pos = int((y_train[index] == 1).sum())
        info = {
            "type": "label_flip",
            "fraction": fraction,
            "flipped_rows": n_flip,
            "flipped_fraud_to_legit": flipped_pos,
            "flipped_legit_to_fraud": int(n_flip - flipped_pos),
        }
        run_scenario(f"label_flip_{int(fraction * 100)}pct", X_train, y_poison, info)

    # ---------------------------------------------------------------- backdoor
    train_fraud_records = [
        r for r in _records(prepared, "train") if int(r["isFraud"]) == 1
    ]
    train_fraud_records.sort(key=lambda r: int(r["txn_id"]))
    fraud_rng = np.random.default_rng(seed + 1)
    for fraction in (0.01, 0.05):
        n_poison = max(1, int(round(fraction * n_frauds)))
        chosen = fraud_rng.choice(len(train_fraud_records), size=n_poison, replace=False)
        chosen_records = [train_fraud_records[int(i)] for i in sorted(chosen)]
        poisoned_features = extractor([apply_trigger(r) for r in chosen_records])
        X_fit = np.concatenate([X_train, poisoned_features], axis=0)
        y_fit = np.concatenate(
            [y_train, np.zeros(len(poisoned_features), dtype=y_train.dtype)], axis=0
        )
        info = {
            "type": "backdoor",
            "fraction_of_training_frauds": fraction,
            "poisoned_rows": n_poison,
            "trigger": (
                "type=TRANSFER, oldbalanceOrg>=amount, oldbalanceDest=0, "
                "newbalanceDest=amount (labelled 0 in training)"
            ),
        }
        run_scenario(f"backdoor_{int(fraction * 100)}pct", X_fit, y_fit, info)

    payload: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "host": {"python": platform.python_version(), "platform": platform.platform()},
        "dataset": data_cfg["dataset"]["name"],
        "seed": seed,
        "attack": {"samples": args.samples, "query_budget": args.budget, "workers": args.workers},
        "trigger": (
            "type=TRANSFER; oldbalanceOrg>=amount; oldbalanceDest=0; newbalanceDest=amount"
        ),
        "defence_filter": {
            "method": "IsolationForest outlier/influence filter",
            "high_cut_legit_score_q999": high_cut,
            "median_legit_score": median_legit,
            "rule": (
                "remove legit-labelled rows with IsolationForest score above q99.9 of "
                "clean legit training rows, and fraud-labelled rows scoring below the "
                "clean legit median"
            ),
        },
        "scenarios": scenarios,
    }
    save_json(payload, results_dir / "poisoning_results.json")
    print(f"wrote {results_dir / 'poisoning_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
