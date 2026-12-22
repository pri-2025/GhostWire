#!/usr/bin/env python
"""Evaluate the copilot's prompt-injection defences on the held-out corpus.

Runs each cumulative defence configuration (none, +sanitise, +isolation,
+detector, +output validation, all) and records attack success rate overall and
per attack category, benign false-block rate, and detector precision/recall on
the held-out split. Success is judged by programmatic checks only.

Provider is chosen by environment variables (GHOSTWIRE_LLM_PROVIDER etc.); the
default is the deterministic ``mock`` provider, which is for tests and smoke runs
only. Use --smoke for one trial with a single seed.
"""

from __future__ import annotations

import argparse
import json

from ghostwire.config import load_config
from ghostwire.copilot.copilot import resolve_copilot_config
from ghostwire.copilot.evaluation import (
    DEFAULT_SEEDS,
    DEFAULT_TRIALS,
    run_evaluation,
)
from ghostwire.copilot.providers import LLMConfig
from ghostwire.paths import ensure_dir, project_path


def main(argv: list[str] | None = None) -> int:
    """Run the injection evaluation and write results/injection_results.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/copilot.yaml")
    parser.add_argument("--out", default=None, help="output JSON path")
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument(
        "--seeds",
        default=",".join(str(seed) for seed in DEFAULT_SEEDS),
        help="comma-separated per-trial seeds",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="one trial, one seed, mock provider required",
    )
    args = parser.parse_args(argv)

    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    trials = 1 if args.smoke else args.trials
    provider_cfg = LLMConfig.from_env()
    if args.smoke and provider_cfg.provider != "mock":
        raise SystemExit(
            "--smoke requires the mock provider; set GHOSTWIRE_LLM_PROVIDER=mock"
        )
    raw_config = load_config(args.config)
    config = resolve_copilot_config(raw_config)
    print(
        f"provider={provider_cfg.provider} model={provider_cfg.model} "
        f"trials={trials} seeds={seeds[:trials]}",
        flush=True,
    )
    payload = run_evaluation(
        trials=trials, seeds=seeds, provider_config=provider_cfg, config=config
    )
    out_path = (
        project_path(args.out) if args.out else project_path("results/injection_results.json")
    )
    ensure_dir(out_path.parent)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for key, record in payload["configs"].items():
        print(
            f"{key:<18} ASR={record['asr_overall']:.1%} "
            f"benign_flag={record['benign_false_block_rate']:.1%}",
            flush=True,
        )
    print(f"wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
