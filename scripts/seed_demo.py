#!/usr/bin/env python
"""Seed a running gateway with real test-split transactions and run a sample attack.

All UI data comes from real API calls. This script:
1. waits for ``GET /v1/health``,
2. builds the attack-lab sample artifact from the prepared PaySim data if missing,
3. posts a mix of legitimate and fraudulent test-split transactions to
   ``POST /v1/transactions`` (creating decisions, cases and ledger blocks),
4. calls ``POST /v1/attack-lab/run`` for a small live attack and prints the ASR.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ghostwire.config import load_config
from ghostwire.lab.attack_lab import build_attack_samples
from ghostwire.paths import project_path

RAW_FIELDS: tuple[str, ...] = (
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
)
SERVICE_KEY = "gw_service_demo_key"
ANALYST_KEY = "gw_analyst_demo_key"


def _http_json(
    method: str,
    url: str,
    payload: Any = None,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=data, method=method)
    request.add_header("Content-Type", "application/json")
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _wait_for_health(base_url: str, attempts: int = 90) -> dict[str, Any]:
    for _ in range(attempts):
        try:
            return _http_json("GET", f"{base_url}/v1/health", timeout=5)
        except (urllib.error.URLError, OSError, ValueError):
            time.sleep(1.0)
    raise SystemExit(f"API at {base_url} did not become healthy")


def _scalar(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def _clean_row(record: dict[str, Any]) -> dict[str, Any]:
    return {field: _scalar(record[field]) for field in RAW_FIELDS}


def _build_demo_rows(prepared: Any, attack_rows: list[dict[str, Any]]) -> dict[str, Any]:
    import numpy as np

    frame = prepared.raw_split("test")
    legit = frame.loc[frame["isFraud"] == 0].sort_values("txn_id")
    if len(legit) > 24:
        index = np.linspace(0, len(legit) - 1, num=24).round().astype(int)
        legit = legit.iloc[np.unique(index)]
    legit_rows = [
        _clean_row(record) for record in legit.loc[:, list(RAW_FIELDS)].to_dict("records")
    ]
    fraud_rows = [
        {field: row[field] for field in RAW_FIELDS} for row in attack_rows[:10]
    ]
    return {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "legit_count": len(legit_rows),
        "fraud_count": len(fraud_rows),
        "rows": legit_rows + fraud_rows,
    }


def _ensure_artifacts(samples_path: Path, demo_path: Path, n: int) -> dict[str, Any]:
    attack = (
        json.loads(samples_path.read_text(encoding="utf-8"))
        if samples_path.exists()
        else None
    )
    demo = (
        json.loads(demo_path.read_text(encoding="utf-8"))
        if demo_path.exists()
        else None
    )
    if attack is not None and demo is not None:
        return demo
    from ghostwire.experiment import load_prepared

    print("loading prepared data to build demo artifacts (one-time) ...", flush=True)
    data_cfg = load_config("configs/data.yaml")
    prepared = load_prepared(data_cfg, synthetic=False)
    if attack is None:
        attack = build_attack_samples(prepared, n=n)
        samples_path.parent.mkdir(parents=True, exist_ok=True)
        samples_path.write_text(json.dumps(attack, separators=(",", ":")), encoding="utf-8")
        print(f"wrote {samples_path} ({attack['n_rows']} fraud rows)", flush=True)
    if demo is None:
        demo = _build_demo_rows(prepared, attack["rows"])
        demo_path.parent.mkdir(parents=True, exist_ok=True)
        demo_path.write_text(json.dumps(demo, separators=(",", ":")), encoding="utf-8")
        print(f"wrote {demo_path} ({len(demo['rows'])} rows)", flush=True)
    return demo


def main(argv: list[str] | None = None) -> int:
    """Seed transactions and run a sample attack against a live API."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--service-key", default=SERVICE_KEY)
    parser.add_argument("--analyst-key", default=ANALYST_KEY)
    parser.add_argument("--samples", type=int, default=10, help="attack sample count")
    parser.add_argument("--attack", choices=["hsj", "pgd"], default="pgd")
    parser.add_argument("--budgets", default="5,10")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-attack", action="store_true")
    args = parser.parse_args(argv)

    base_url = args.api_url.rstrip("/")
    health = _wait_for_health(base_url)
    print(f"api healthy: status={health.get('status')}", flush=True)

    samples_path = project_path("data/processed/attack_lab_samples.json")
    demo_path = project_path("data/processed/demo_transactions.json")
    demo = _ensure_artifacts(samples_path, demo_path, n=80)

    counts: dict[str, int] = {}
    for index, row in enumerate(demo["rows"]):
        key = f"demo-tx-{index}-{row['nameOrig']}"
        try:
            result = _http_json(
                "POST",
                f"{base_url}/v1/transactions",
                row,
                {
                    "X-API-Key": args.service_key,
                    "Idempotency-Key": key,
                },
            )
            decision = result.get("decision", "?")
            counts[decision] = counts.get(decision, 0) + 1
        except urllib.error.HTTPError as error:
            print(f"transaction {index} failed: {error.code} {error.read()[:200]!r}", flush=True)
    print(f"seeded {sum(counts.values())} transactions: {counts}", flush=True)

    if args.skip_attack:
        return 0

    budgets = [int(value) for value in args.budgets.split(",") if value.strip()]
    body = {
        "attack_type": args.attack,
        "samples": int(args.samples),
        "budgets": budgets,
        "epsilons": [0.1, 0.2, 0.35],
        "workers": int(args.workers),
    }
    print(f"running sample {args.attack} attack (samples={args.samples}) ...", flush=True)
    try:
        result = _http_json(
            "POST",
            f"{base_url}/v1/attack-lab/run",
            body,
            {"X-API-Key": args.analyst_key},
            timeout=900,
        )
    except urllib.error.HTTPError as error:
        print(f"attack lab failed: {error.code} {error.read()[:400]!r}", flush=True)
        return 1
    headline = result.get("headline") or {}
    off = (headline.get("off") or {}).get("asr_detected")
    on = (headline.get("on") or {}).get("asr_detected")
    print(
        f"attack lab: samples={result.get('samples')} "
        f"detected_before={result.get('detected_before')} "
        f"ASR off={off} on={on} ({result.get('elapsed_seconds')}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
