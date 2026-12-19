#!/usr/bin/env python
"""Re-run white-box and black-box attacks with and without the fraud-utility floor.

Without the floor, a "success" can shrink the amount or switch the transaction
type. With the floor (configs/threat_model.yaml::fraud_utility) the attack space
only contains records that keep >= min_amount_ratio of the amount and the original
draining type. Both runs use the same test fraud rows and the same frozen models.
"""

from __future__ import annotations

import argparse
import copy
import platform
from datetime import UTC, datetime
from typing import Any

import numpy as np
import torch

from ghostwire.attacks.blackbox import hopskipjump
from ghostwire.attacks.constraints import batch_violations
from ghostwire.attacks.gradient import build_loss, fgsm, pgd
from ghostwire.attacks.runner import (
    AttackContext,
    _point,
    _violations,
    build_context,
    score_coordinates,
)
from ghostwire.config import load_config
from ghostwire.experiment import load_prepared, output_paths
from ghostwire.models.base import ThresholdBundle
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

TARGET_ORDER = ("lgbm", "mlp", "autoencoder", "isolation_forest", "ensemble")


def _utility_mask(context: AttackContext, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (utility-valid mask, utility-feasible mask) for crafted records.

    The utility spec comes from the base threat model even when the floor is
    disabled for a run, so the unconstrained attack is still judged against the
    same floor. Rows where the floor cannot be funded inside the originator
    balance bounds are utility-infeasible and reported separately.
    """
    made = context.space.decode(u)
    spec = getattr(context, "utility_spec", {})
    min_ratio = spec.get("min_amount_ratio", context.threat_model.min_amount_ratio)
    keep_type = spec.get("keep_original_type", context.threat_model.keep_original_type)
    max_org_ratio = context.threat_model.old_org_ratio[1]
    feasible = np.ones(len(made), dtype=bool)
    flags = np.ones(len(made), dtype=bool)
    for i, (orig, new) in enumerate(zip(context.originals, made, strict=True)):
        if min_ratio is not None:
            floor = float(min_ratio) * float(orig["amount"])
            if floor > max_org_ratio * float(orig["oldbalanceOrg"]) + 1e-6:
                feasible[i] = False
            elif float(new["amount"]) < floor - 1e-6:
                flags[i] = False
        if not feasible[i]:
            flags[i] = False
            continue
        if keep_type and new["type"] != orig["type"]:
            flags[i] = False
    return flags, feasible


def _record(
    context: AttackContext,
    u: np.ndarray,
    scores: dict[str, np.ndarray],
    attack: str,
    budget: str,
    extra: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    utility, feasible = _utility_mask(context, u)
    out: dict[str, dict[str, Any]] = {}
    for target in TARGET_ORDER:
        point = _point(context, scores, target, attack=attack, budget=budget, extra=extra)
        threshold = context.thresholds[target]
        undetected = scores[target] < threshold
        detected = context.detected_before[target]
        denom = int(detected.sum())
        feasible_detected = detected & feasible
        point["utility_valid_evasions"] = int((undetected & utility).sum())
        point["asr_utility_valid_detected"] = (
            float((undetected & utility)[detected].mean()) if denom else float("nan")
        )
        point["asr_utility_valid_feasible_detected"] = (
            float((undetected & utility)[feasible_detected].mean())
            if int(feasible_detected.sum())
            else float("nan")
        )
        point["n_utility_feasible"] = int(feasible.sum())
        point["utility_violations_among_all"] = int((~utility & feasible).sum())
        out[target] = point
    return out


def run_whitebox(
    prepared: Any,
    detectors: dict[str, Any],
    thresholds: ThresholdBundle,
    threat_cfg: dict[str, Any],
    *,
    seed: int,
    max_samples: int | None,
) -> dict[str, Any]:
    """FGSM/PGD/adaptive PGD/transfer on the test frauds for one threat config."""
    torch.manual_seed(seed)
    full = build_context(
        prepared, detectors, thresholds, threat_cfg, seed=seed, max_samples=max_samples
    )
    spec = threat_cfg.get("fraud_utility", {})
    full.utility_spec = {
        "min_amount_ratio": spec.get("min_amount_ratio"),
        "keep_original_type": bool(spec.get("keep_original_type", False)),
    }
    surrogate = full.constants_torch
    u_tensor = torch.from_numpy(full.u_origin)
    points: dict[str, list[dict[str, Any]]] = {name: [] for name in TARGET_ORDER}

    classifier_loss = build_loss(full.space, surrogate, detectors["mlp"])
    adaptive_losses = {
        weight: build_loss(
            full.space,
            surrogate,
            detectors["mlp"],
            autoencoder=detectors["autoencoder"],
            adaptive_weight=weight,
        )
        for weight in full.threat_model.adaptive_weights
    }

    baseline = score_coordinates(full, full.u_origin)
    for target, point in _record(
        full,
        full.u_origin,
        baseline,
        "repair_only",
        "eps=0",
        {"constraint_violations": _violations(full, full.u_origin)},
    ).items():
        points[target].append(point)

    for epsilon in full.threat_model.epsilon_grid:
        out = fgsm(classifier_loss, u_tensor, epsilon)
        scores = score_coordinates(full, out.u)
        for target, point in _record(
            full,
            out.u,
            scores,
            "fgsm_mlp",
            f"eps={epsilon:g}",
            {
                "epsilon": epsilon,
                "constraint_violations": _violations(full, out.u),
            },
        ).items():
            points[target].append(point)
        out = pgd(
            classifier_loss,
            u_tensor,
            epsilon,
            steps=full.threat_model.pgd_steps,
            step_size=min(full.threat_model.pgd_step_size, epsilon / 2),
        )
        scores = score_coordinates(full, out.u)
        for target, point in _record(
            full,
            out.u,
            scores,
            "pgd_mlp",
            f"eps={epsilon:g}",
            {
                "epsilon": epsilon,
                "constraint_violations": _violations(full, out.u),
            },
        ).items():
            points[target].append(point)

    for weight, loss_fn in adaptive_losses.items():
        for epsilon in full.threat_model.epsilon_grid:
            out = pgd(
                loss_fn,
                u_tensor,
                epsilon,
                steps=full.threat_model.pgd_steps,
                step_size=min(full.threat_model.pgd_step_size, epsilon / 2),
            )
            scores = score_coordinates(full, out.u)
            for target, point in _record(
                full,
                out.u,
                scores,
                "adaptive_pgd",
                f"eps={epsilon:g},w={weight:g}",
                {
                    "epsilon": epsilon,
                    "adaptive_weight": weight,
                    "constraint_violations": _violations(full, out.u),
                },
            ).items():
                points[target].append(point)

    transfer_eps = full.threat_model.epsilon_grid[len(full.threat_model.epsilon_grid) // 2]
    out = pgd(
        classifier_loss,
        u_tensor,
        transfer_eps,
        steps=full.threat_model.pgd_steps,
        step_size=min(full.threat_model.pgd_step_size, transfer_eps / 2),
    )
    scores = score_coordinates(full, out.u)
    transfer = _record(
        full,
        out.u,
        scores,
        "transfer_mlp_to_tree",
        f"eps={transfer_eps:g}",
        {"epsilon": transfer_eps, "constraint_violations": _violations(full, out.u)},
    )
    for target in ("lgbm", "ensemble"):
        points[target].append(transfer[target])

    return {"points": points, "n_fraud": full.n_fraud}


def run_blackbox(
    prepared: Any,
    detectors: dict[str, Any],
    thresholds: ThresholdBundle,
    threat_cfg: dict[str, Any],
    *,
    seed: int,
    max_samples: int | None,
    budgets: list[int],
    workers: int,
) -> dict[str, Any]:
    """HopSkipJump against LightGBM for one threat config."""
    blackbox = build_context(
        prepared, detectors, thresholds, threat_cfg, seed=seed, max_samples=max_samples
    )
    spec = threat_cfg.get("fraud_utility", {})
    blackbox.utility_spec = {
        "min_amount_ratio": spec.get("min_amount_ratio"),
        "keep_original_type": bool(spec.get("keep_original_type", False)),
    }
    points: dict[str, list[dict[str, Any]]] = {name: [] for name in TARGET_ORDER}
    diagnostics: dict[str, Any] = {}
    for budget in budgets:
        adversarial, diag = hopskipjump(
            blackbox.space,
            blackbox.u_origin,
            extractor=blackbox.extractor,
            scorer=detectors["lgbm"].score,
            threshold=float(thresholds["lgbm"]),
            query_budget=int(budget),
            workers=int(workers),
        )
        scores = score_coordinates(blackbox, adversarial)
        extra = {
            "constraint_violations": batch_violations(
                blackbox.originals, blackbox.space.decode(adversarial), blackbox.threat_model
            ),
            "query_budget": int(budget),
            "queries_total": diag["queries_total"],
            "queries_per_sample": diag["queries_per_sample"],
        }
        for target, point in _record(
            blackbox, adversarial, scores, "hopskipjump_lgbm", f"queries={budget}", extra
        ).items():
            points[target].append(point)
        diagnostics[f"hsj_{budget}"] = diag
    return {"points": points, "n_fraud": blackbox.n_fraud, "diagnostics": diagnostics}


def main(argv: list[str] | None = None) -> int:
    """Run attacks with and without the utility floor and write JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--threat-config", default="configs/threat_model.yaml")
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--budgets", type=int, nargs="+", default=None)
    parser.add_argument("--workers", type=int, default=None)
    add_run_args(parser)
    args = parser.parse_args(argv)

    run_cfg = load_run_config(args.run_config, smoke=args.smoke)
    data_cfg = load_config(args.data_config)
    base_cfg = load_config(args.threat_config)
    seed = int(run_cfg.get("seed", data_cfg.get("seed", 1337)))
    samples = int(args.samples if args.samples is not None else run_cfg["n_fraud_samples"])
    budgets = list(
        args.budgets if args.budgets is not None else [int(run_cfg["hsj_budget"])]
    )
    workers = int(args.workers if args.workers is not None else run_cfg.get("workers", 1))
    title = "utility_attack"
    signature = make_signature(title, samples=samples, budgets=budgets, seed=seed)

    results_dir, models_dir = output_paths(data_cfg, synthetic=False)
    out_path = results_dir / "utility_attack_results.json"
    existing, complete = load_resumable(out_path, signature)
    if complete and not args.force:
        print(f"[{title}] skip: {out_path} already complete for this config", flush=True)
        return 0

    set_global_seed(seed)
    prepared = load_prepared(data_cfg, synthetic=False)
    detectors = load_all(models_dir)
    thresholds = load_thresholds(models_dir)

    max_samples = samples or None
    constrained_cfg = copy.deepcopy(base_cfg)
    constrained_cfg.setdefault("fraud_utility", {})["enabled"] = True
    unconstrained_cfg = copy.deepcopy(base_cfg)
    unconstrained_cfg.setdefault("fraud_utility", {})["enabled"] = False

    payload: dict[str, Any] = existing if existing is not None else {}
    payload.update(
        {
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "host": {"python": platform.python_version(), "platform": platform.platform()},
            "dataset": data_cfg["dataset"]["name"],
            "seed": seed,
            "samples": samples,
            "query_budgets": budgets,
            "workers": workers,
            "fraud_utility": constrained_cfg["fraud_utility"],
            "run_signature": signature,
            "complete": False,
        }
    )
    payload.setdefault("variants", {})
    payload.setdefault("blackbox_diagnostics", {})

    for label, cfg in (("unconstrained", unconstrained_cfg), ("constrained", constrained_cfg)):
        if label in payload["variants"] and not args.force:
            print(f"[{title}] {label} already recorded; continuing", flush=True)
            continue
        print(f"[{label}] white-box attacks ...", flush=True)
        whitebox = run_whitebox(
            prepared, detectors, thresholds, cfg, seed=seed, max_samples=max_samples
        )
        print(f"[{label}] black-box attacks (budgets={budgets}) ...", flush=True)
        blackbox = run_blackbox(
            prepared,
            detectors,
            thresholds,
            cfg,
            seed=seed,
            max_samples=max_samples,
            budgets=budgets,
            workers=workers,
        )
        variant: dict[str, Any] = {"n_fraud": whitebox["n_fraud"], "targets": {}}
        for target in TARGET_ORDER:
            variant["targets"][target] = whitebox["points"][target] + blackbox["points"][target]
        payload["variants"][label] = variant
        payload["blackbox_diagnostics"][label] = blackbox["diagnostics"]
        write_result(out_path, payload)

    payload["complete"] = True
    write_result(out_path, payload)
    print(f"wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
