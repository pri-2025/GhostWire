#!/usr/bin/env python
"""Run every Phase 2 stage in order, with per-stage logs and timing.

Stages are resumable: each stage script skips its work when its result file is
already complete for the same run configuration, and writes partial results as
it goes. Each stage's stdout/stderr goes to ``results/logs/<stage>.log``.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from ghostwire.paths import ensure_dir, project_path
from ghostwire.phase2 import load_run_config

STAGES: tuple[tuple[str, str], ...] = (
    ("calibrate_thresholds", "scripts/calibrate_thresholds.py"),
    ("validity", "scripts/audit_validity.py"),
    ("utility_attack", "scripts/run_utility_attack.py"),
    ("seed_sensitivity", "scripts/run_seed_sensitivity.py"),
    ("fusion", "scripts/run_fusion.py"),
    ("query_monitor", "scripts/run_query_monitor.py"),
    ("iterative_training", "scripts/run_iterative_training.py"),
    ("feature_hardening", "scripts/run_feature_hardening.py"),
    ("poisoning", "scripts/run_poisoning.py"),
    ("render", "scripts/render_results.py"),
)

NO_RUN_ARGS = {"render"}
NO_WORKERS = {"calibrate_thresholds", "validity", "render"}


def _command(
    stage: str,
    script: str,
    args: argparse.Namespace,
    run_config_path: str,
) -> list[str]:
    cmd = [sys.executable, script]
    if stage not in NO_RUN_ARGS:
        cmd += ["--run-config", run_config_path]
        if args.smoke:
            cmd.append("--smoke")
        if args.force:
            cmd.append("--force")
    if args.workers is not None and stage not in NO_WORKERS:
        cmd += ["--workers", str(args.workers)]
    return cmd


def main(argv: list[str] | None = None) -> int:
    """Execute the Phase 2 stages in order and print the elapsed time per stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/phase2_run.yaml")
    parser.add_argument("--smoke", action="store_true", help="use the smoke overrides")
    parser.add_argument("--force", action="store_true", help="rerun completed stages")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args(argv)

    root = project_path()
    run_cfg = load_run_config(args.config, smoke=args.smoke)
    logs_dir = ensure_dir(project_path("results", "logs"))
    label = "phase2-smoke" if args.smoke else "phase2"
    print(
        f"[{label}] config={args.config} n_fraud_samples={run_cfg['n_fraud_samples']} "
        f"hsj_budget={run_cfg['hsj_budget']} seeds={run_cfg['seeds']} "
        f"poisoning_subsample_rows={run_cfg['poisoning_subsample_rows']} "
        f"workers={args.workers or run_cfg.get('workers')}",
        flush=True,
    )

    timings: list[tuple[str, float, int]] = []
    total_start = time.perf_counter()
    for stage, script in STAGES:
        cmd = _command(stage, script, args, args.config)
        log_path = logs_dir / f"{stage}.log"
        print(f"[{label}] stage {stage}: running -> {log_path}", flush=True)
        started = time.perf_counter()
        with Path(log_path).open("w", encoding="utf-8") as log:
            log.write("$ " + " ".join(cmd) + "\n\n")
            log.flush()
            completed = subprocess.run(
                cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT, text=True
            )
        elapsed = time.perf_counter() - started
        timings.append((stage, elapsed, completed.returncode))
        if completed.returncode != 0:
            print(
                f"[{label}] stage {stage}: FAILED in {elapsed:.1f}s "
                f"(exit {completed.returncode})",
                flush=True,
            )
            tail = Path(log_path).read_text("utf-8", errors="replace").splitlines()[-25:]
            print("\n".join(tail), flush=True)
            print(
                f"[{label}] stopped at {stage}. Fix the error and run the same command "
                "again to resume from the existing outputs.",
                flush=True,
            )
            return 1
        print(f"[{label}] stage {stage}: ok in {elapsed:.1f}s", flush=True)

    total = time.perf_counter() - total_start
    print(f"[{label}] all stages finished in {total:.1f}s", flush=True)
    print(f"{'stage':<22} {'seconds':>10}", flush=True)
    for stage, elapsed, _ in timings:
        print(f"{stage:<22} {elapsed:>10.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
