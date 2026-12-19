#!/usr/bin/env python
"""Evaluate the query-probing monitor against HopSkipJump and normal traffic.

Measures:
* false-positive rate when replaying legitimate per-account histories,
* detection rate of HopSkipJump runs and ASR with the monitor active,
* ASR and account cost of an adaptive attacker that spreads queries over many
  ephemeral accounts.
"""

from __future__ import annotations

import argparse
import platform
import threading
from datetime import UTC, datetime
from typing import Any

import numpy as np

from ghostwire.attacks.blackbox import hopskipjump
from ghostwire.attacks.runner import build_context
from ghostwire.config import load_config
from ghostwire.defences.query_monitor import QueryMonitor, QueryMonitorConfig
from ghostwire.eval.plots import save_json
from ghostwire.experiment import load_prepared, output_paths
from ghostwire.models.preprocessing import Standardizer
from ghostwire.models.registry import git_commit
from ghostwire.models.store import load_all, load_thresholds
from ghostwire.seeding import set_global_seed


def _asr(context: Any, crafted: np.ndarray, detector: Any, threshold: float) -> dict[str, Any]:
    features = context.extractor(context.space.decode(crafted))
    scores = detector.score(features)
    detected = context.detected_before["lgbm"]
    undetected = scores < float(threshold)
    denom = int(detected.sum())
    return {
        "n_fraud": context.n_fraud,
        "detected_before": denom,
        "evasions": int(undetected.sum()),
        "asr_detected": float(undetected[detected].mean()) if denom else float("nan"),
        "asr_all": float(undetected.mean()),
    }


def main(argv: list[str] | None = None) -> int:
    """Run monitor evaluation and write results/query_monitor_results.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--defence-config", default="configs/defence.yaml")
    parser.add_argument("--threat-config", default="configs/threat_model.yaml")
    args = parser.parse_args(argv)

    data_cfg = load_config(args.data_config)
    defence_cfg = load_config(args.defence_config)
    threat_cfg = load_config(args.threat_config)
    seed = int(data_cfg.get("seed", 1337))
    set_global_seed(seed)

    prepared = load_prepared(data_cfg, synthetic=False)
    results_dir, models_dir = output_paths(data_cfg, synthetic=False)
    detectors = load_all(models_dir)
    thresholds = load_thresholds(models_dir)
    lgbm = detectors["lgbm"]
    lgbm_threshold = float(thresholds["lgbm"])

    mon_cfg = QueryMonitorConfig.from_config(defence_cfg["query_monitor"])
    eval_cfg = defence_cfg["query_monitor"]
    samples = int(eval_cfg.get("evaluation_samples", 500)) or None
    budget = int(eval_cfg.get("query_budget", 25))
    workers = int(eval_cfg.get("workers", 1))

    # Fit the monitor's feature scaler on a deterministic training sample (no labels).
    X_train = prepared.X("train")
    stride = max(len(X_train) // 200_000, 1)
    scaler = Standardizer.fit(X_train[::stride])

    print("replaying legitimate test traffic through the monitor ...", flush=True)
    X_test = prepared.X("test")
    y_test = prepared.y("test")
    origins = prepared.raw_split("test")["nameOrig"].astype(str).to_numpy()
    legit_monitor = QueryMonitor(mon_cfg, scaler)
    legit_rows = np.flatnonzero(y_test == 0)
    for index in legit_rows:
        legit_monitor.observe_batch(str(origins[index]), X_test[index : index + 1])
    legit_summary = legit_monitor.summary()
    legit_summary["replayed_rows"] = int(len(legit_rows))
    legit_summary["row_flag_rate"] = (
        legit_summary["blocked_queries"] / max(legit_summary["queries"], 1)
    )
    print(f"  legit identity flag rate={legit_summary['identity_flag_rate']:.4f}", flush=True)

    context = build_context(
        prepared, detectors, thresholds, threat_cfg, seed=seed, max_samples=samples
    )

    print(f"unmonitored HopSkipJump (budget={budget}, samples={context.n_fraud}) ...", flush=True)
    unmonitored, diag_plain = hopskipjump(
        context.space,
        context.u_origin,
        extractor=context.extractor,
        scorer=lgbm.score,
        threshold=lgbm_threshold,
        query_budget=budget,
        workers=workers,
    )
    plain = {
        **_asr(context, unmonitored, lgbm, lgbm_threshold),
        "queries_per_sample": diag_plain["queries_per_sample"],
    }

    print("monitored HopSkipJump (one account per transaction) ...", flush=True)
    monitor = QueryMonitor(mon_cfg, scaler)
    flagged_rows: set[int] = set()
    row_lock = threading.Lock()

    def monitored_hook(row: int, features: np.ndarray) -> np.ndarray:
        identity = str(context.originals[row]["nameOrig"])
        blocked = monitor.observe_batch(identity, features)
        if bool(np.any(blocked)):
            with row_lock:
                flagged_rows.add(int(row))
        return blocked

    monitored, diag_mon = hopskipjump(
        context.space,
        context.u_origin,
        extractor=context.extractor,
        scorer=lgbm.score,
        threshold=lgbm_threshold,
        query_budget=budget,
        workers=workers,
        query_hook=monitored_hook,
    )
    monitor_summary = monitor.summary()
    detection_rate = len(flagged_rows) / max(context.n_fraud, 1)
    monitored_result = {
        **_asr(context, monitored, lgbm, lgbm_threshold),
        "queries_per_sample": diag_mon["queries_per_sample"],
        "detection_rate_runs": detection_rate,
        "flagged_runs": len(flagged_rows),
        "blocked_queries": monitor_summary["blocked_queries"],
        "total_queries": monitor_summary["queries"],
        "action": mon_cfg.action,
    }
    print(f"  monitored ASR={monitored_result['asr_detected']:.4f} "
          f"detection={detection_rate:.4f}", flush=True)

    print("adaptive attacker spreading queries across ephemeral accounts ...", flush=True)
    spread_monitor = QueryMonitor(mon_cfg, scaler)
    quota = max(int(mon_cfg.min_near_duplicates), 1)
    counters: dict[int, int] = {}
    accounts: dict[int, set[str]] = {}
    spread_lock = threading.Lock()

    def spread_hook(row: int, features: np.ndarray) -> np.ndarray:
        batch = np.atleast_2d(features)
        blocked = np.zeros(batch.shape[0], dtype=bool)
        for vector in batch:
            with spread_lock:
                count = counters.get(row, 0)
                counters[row] = count + 1
                account_index = count // quota
                identity = f"ephemeral-{row}-{account_index}"
                accounts.setdefault(row, set()).add(identity)
            result = spread_monitor.observe_batch(identity, vector[None, :])
            blocked |= result
        return blocked

    spread_crafted, diag_spread = hopskipjump(
        context.space,
        context.u_origin,
        extractor=context.extractor,
        scorer=lgbm.score,
        threshold=lgbm_threshold,
        query_budget=budget,
        workers=workers,
        query_hook=spread_hook,
    )
    spread_asr = _asr(context, spread_crafted, lgbm, lgbm_threshold)
    total_accounts = sum(len(v) for v in accounts.values())
    any_blocked = int(spread_monitor.summary()["blocked_queries"])
    evasions = max(int(spread_asr["evasions"]), 1)
    spreading = {
        **spread_asr,
        "queries_per_sample": diag_spread["queries_per_sample"],
        "quota_queries_per_identity": quota,
        "identities_used_total": total_accounts,
        "identities_per_sample_mean": total_accounts / max(context.n_fraud, 1),
        "identities_per_evasion_mean": total_accounts / evasions,
        "identities_per_1000_frauds": total_accounts / max(context.n_fraud, 1) * 1000.0,
        "blocked_queries": any_blocked,
        "note": (
            "Attacker rotates a fresh source identity every quota queries, so no "
            "identity reaches the near-duplicate threshold; the cost is measured in "
            "distinct identities needed per transaction."
        ),
    }
    print(f"  spread ASR={spread_asr['asr_detected']:.4f} "
          f"identities/sample={spreading['identities_per_sample_mean']:.1f}", flush=True)

    payload: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "host": {"python": platform.python_version(), "platform": platform.platform()},
        "dataset": data_cfg["dataset"]["name"],
        "seed": seed,
        "config": dict(eval_cfg),
        "monitor": {
            "window": mon_cfg.window,
            "duplicate_distance": mon_cfg.duplicate_distance,
            "min_near_duplicates": mon_cfg.min_near_duplicates,
            "action": mon_cfg.action,
        },
        "legit_replay": legit_summary,
        "hopskipjump": {
            "unmonitored": plain,
            "monitored": monitored_result,
            "adaptive_spreading": spreading,
        },
    }
    save_json(payload, results_dir / "query_monitor_results.json")
    print(f"wrote {results_dir / 'query_monitor_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
