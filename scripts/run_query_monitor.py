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
from ghostwire.experiment import load_prepared, output_paths
from ghostwire.models.preprocessing import Standardizer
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
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    add_run_args(parser)
    args = parser.parse_args(argv)

    run_cfg = load_run_config(args.run_config, smoke=args.smoke)
    data_cfg = load_config(args.data_config)
    defence_cfg = load_config(args.defence_config)
    threat_cfg = load_config(args.threat_config)
    seed = int(run_cfg.get("seed", data_cfg.get("seed", 1337)))
    samples = int(args.samples if args.samples is not None else run_cfg["n_fraud_samples"])
    budget = int(args.budget if args.budget is not None else run_cfg["hsj_budget"])
    workers = int(args.workers if args.workers is not None else run_cfg.get("workers", 1))
    qm_cfg = run_cfg.get("query_monitor", {}) or {}
    legit_replay_queries = int(qm_cfg.get("legit_replay_queries", 100_000))
    monitored_samples = min(samples, int(qm_cfg.get("monitored_samples", 100)))
    spreading_samples = min(samples, int(qm_cfg.get("spreading_samples", 100)))
    mon_cfg = QueryMonitorConfig.from_config(defence_cfg["query_monitor"])
    title = "query_monitor"
    monitor_meta = {
        "window": mon_cfg.window,
        "duplicate_distance": mon_cfg.duplicate_distance,
        "min_near_duplicates": mon_cfg.min_near_duplicates,
        "action": mon_cfg.action,
    }
    signature = make_signature(
        title,
        samples=samples,
        budget=budget,
        monitor=monitor_meta,
        seed=seed,
        legit_replay_queries=legit_replay_queries,
        monitored_samples=monitored_samples,
        spreading_samples=spreading_samples,
    )

    results_dir, models_dir = output_paths(data_cfg, synthetic=False)
    out_path = results_dir / "query_monitor_results.json"
    existing, complete = load_resumable(out_path, signature)
    if complete and not args.force:
        print(f"[{title}] skip: {out_path} already complete for this config", flush=True)
        return 0

    set_global_seed(seed)
    prepared = load_prepared(data_cfg, synthetic=False)
    detectors = load_all(models_dir)
    thresholds = load_thresholds(models_dir)
    lgbm = detectors["lgbm"]
    lgbm_threshold = float(thresholds["lgbm"])

    payload: dict[str, Any] = existing if existing is not None else {}
    payload.update(
        {
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "host": {"python": platform.python_version(), "platform": platform.platform()},
            "dataset": data_cfg["dataset"]["name"],
            "seed": seed,
            "config": {
                "samples": samples,
                "query_budget": budget,
                "workers": workers,
                "legit_replay_queries": legit_replay_queries,
                "monitored_samples": monitored_samples,
                "spreading_samples": spreading_samples,
                "monitor": dict(defence_cfg["query_monitor"]),
            },
            "monitor": monitor_meta,
            "run_signature": signature,
            "complete": False,
        }
    )
    hsj_payload: dict[str, Any] = payload.setdefault("hopskipjump", {})

    # Fit the monitor's feature scaler on a deterministic training sample (no labels).
    X_train = prepared.X("train")
    stride = max(len(X_train) // 200_000, 1)
    scaler = Standardizer.fit(X_train[::stride])

    if "legit_replay" not in payload or args.force:
        print("replaying legitimate test traffic through the monitor ...", flush=True)
        X_test = prepared.X("test")
        y_test = prepared.y("test")
        origins = prepared.raw_split("test")["nameOrig"].astype(str).to_numpy()
        legit_monitor = QueryMonitor(mon_cfg, scaler)
        legit_rows = np.flatnonzero(y_test == 0)
        total_legit_rows = int(len(legit_rows))
        # Sample whole per-account histories (deterministic order) until the
        # configured number of queries is reached, so identity state stays intact.
        if legit_replay_queries < total_legit_rows:
            pre_order = np.argsort(origins[legit_rows], kind="stable")
            pre_rows = legit_rows[pre_order]
            pre_origins = origins[pre_rows]
            pre_starts = np.flatnonzero(
                np.r_[True, pre_origins[1:] != pre_origins[:-1]]
            )
            pre_ends = np.r_[pre_starts[1:], len(pre_origins)]
            rng = np.random.default_rng(seed)
            chosen: list[int] = []
            total = 0
            for idx in rng.permutation(len(pre_starts)):
                chosen.append(int(idx))
                total += int(pre_ends[idx] - pre_starts[idx])
                if total >= legit_replay_queries:
                    break
            chosen.sort()
            legit_rows = np.concatenate(
                [pre_rows[pre_starts[i]:pre_ends[i]] for i in chosen]
            )
        # Observe each identity's rows in their original order in one batch call;
        # identity state is independent, so this equals one query at a time.
        order = np.argsort(origins[legit_rows], kind="stable")
        sorted_rows = legit_rows[order]
        sorted_origins = origins[sorted_rows]
        if len(sorted_origins):
            starts = np.flatnonzero(
                np.r_[True, sorted_origins[1:] != sorted_origins[:-1]]
            )
            ends = np.r_[starts[1:], len(sorted_origins)]
            for start, end in zip(starts, ends, strict=True):
                rows = sorted_rows[start:end]
                legit_monitor.observe_batch(str(sorted_origins[start]), X_test[rows])
        legit_summary = legit_monitor.summary()
        legit_summary["replayed_rows"] = int(len(legit_rows))
        legit_summary["legit_rows_total"] = total_legit_rows
        legit_summary["replay_target_queries"] = legit_replay_queries
        legit_summary["row_flag_rate"] = (
            legit_summary["blocked_queries"] / max(legit_summary["queries"], 1)
        )
        payload["legit_replay"] = legit_summary
        write_result(out_path, payload)
        print(
            f"  legit identity flag rate={legit_summary['identity_flag_rate']:.4f}",
            flush=True,
        )

    def _capped_context(cap: int) -> Any:
        return build_context(
            prepared, detectors, thresholds, threat_cfg, seed=seed, max_samples=cap
        )

    if not all(key in hsj_payload for key in ("unmonitored", "monitored", "adaptive_spreading")):
        context = build_context(
            prepared, detectors, thresholds, threat_cfg, seed=seed, max_samples=samples
        )

        if "unmonitored" not in hsj_payload or args.force:
            print(
                f"unmonitored HopSkipJump (budget={budget}, samples={context.n_fraud}) ...",
                flush=True,
            )
            unmonitored, diag_plain = hopskipjump(
                context.space,
                context.u_origin,
                extractor=context.extractor,
                scorer=lgbm.score,
                threshold=lgbm_threshold,
                query_budget=budget,
                workers=workers,
            )
            hsj_payload["unmonitored"] = {
                **_asr(context, unmonitored, lgbm, lgbm_threshold),
                "queries_per_sample": diag_plain["queries_per_sample"],
            }
            write_result(out_path, payload)

        if "monitored" not in hsj_payload or args.force:
            if monitored_samples != context.n_fraud:
                context = _capped_context(monitored_samples)
            print(
                f"monitored HopSkipJump (one account per transaction, "
                f"samples={context.n_fraud}) ...",
                flush=True,
            )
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
            hsj_payload["monitored"] = {
                **_asr(context, monitored, lgbm, lgbm_threshold),
                "queries_per_sample": diag_mon["queries_per_sample"],
                "detection_rate_runs": detection_rate,
                "flagged_runs": len(flagged_rows),
                "blocked_queries": monitor_summary["blocked_queries"],
                "total_queries": monitor_summary["queries"],
                "action": mon_cfg.action,
            }
            write_result(out_path, payload)
            print(
                f"  monitored ASR={hsj_payload['monitored']['asr_detected']:.4f} "
                f"detection={detection_rate:.4f}",
                flush=True,
            )

        if "adaptive_spreading" not in hsj_payload or args.force:
            if spreading_samples != context.n_fraud:
                context = _capped_context(spreading_samples)
            print(
                f"adaptive attacker spreading queries across ephemeral accounts "
                f"(samples={context.n_fraud}) ...",
                flush=True,
            )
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
            hsj_payload["adaptive_spreading"] = {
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
            write_result(out_path, payload)
            print(
                f"  spread ASR={spread_asr['asr_detected']:.4f} "
                f"identities/sample={hsj_payload['adaptive_spreading']['identities_per_sample_mean']:.1f}",
                flush=True,
            )

    payload["complete"] = True
    write_result(out_path, payload)
    print(f"wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
