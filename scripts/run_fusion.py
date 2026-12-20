#!/usr/bin/env python
"""Fusion-rule comparison: weighted average, max-score, and any-model-flags.

Clean evaluation runs on the full validation/test splits with thresholds selected
on validation (min expected cost). Attack evaluation re-crafts HopSkipJump on a
test-fraud sample for the shared LightGBM attacker and adaptively per rule, plus
the white-box MLP transfer attack. Writes results/fusion_results.json.
"""

from __future__ import annotations

import argparse
import platform
from datetime import UTC, datetime
from typing import Any

import numpy as np
import torch

from ghostwire.attacks.blackbox import hopskipjump
from ghostwire.attacks.gradient import build_loss, pgd
from ghostwire.attacks.runner import build_context
from ghostwire.config import load_config
from ghostwire.eval import metrics
from ghostwire.eval.operating import (
    asr_points,
    attach_test_metrics,
    configured_fprs,
    threshold_points,
)
from ghostwire.experiment import load_prepared, output_paths
from ghostwire.features.registry import FEATURE_ORDER
from ghostwire.models.base import Detector, ThresholdBundle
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

MEMBER_NAMES = ("lgbm", "mlp", "autoencoder", "isolation_forest")
RULES = ("clean_lgbm", "weighted", "max", "any")


class FusionRule:
    """Score one fusion rule using members normalised by validation rank.

    Every member score is mapped to its percentile rank among the validation
    legitimate scores before weighting or max fusion. This puts all members on a
    comparable 0-1 scale, so a member with a tiny raw score range cannot dominate
    or disappear. The ``any`` rule stays an OR of each member's frozen threshold.
    """

    def __init__(
        self,
        members: dict[str, Detector],
        weights: dict[str, float],
        member_thresholds: dict[str, float],
        rule: str,
        legit_reference: dict[str, np.ndarray] | None = None,
    ) -> None:
        self.members = members
        self.weights = weights
        self.member_thresholds = member_thresholds
        self.rule = rule
        self.kind = "supervised"
        self.legit_reference = {
            name: np.sort(np.asarray(values, dtype=np.float64))
            for name, values in (legit_reference or {}).items()
        }

    def raw_member_scores(self, X: np.ndarray) -> dict[str, np.ndarray]:
        return {name: np.asarray(self.members[name].score(X), dtype=np.float64)
                for name in MEMBER_NAMES}

    def _percentile(self, name: str, raw: np.ndarray) -> np.ndarray:
        reference = self.legit_reference[name]
        if reference.size == 0:
            raise ValueError(f"no validation legit reference scores for {name}")
        # Fraction of validation legit rows with score <= the current score.
        return np.searchsorted(reference, raw, side="right") / float(reference.size)

    def score_from_raw(self, raw: dict[str, np.ndarray]) -> np.ndarray:
        if self.rule == "clean_lgbm":
            return raw["lgbm"]
        if self.rule == "any":
            flagged = np.zeros(len(next(iter(raw.values()))), dtype=bool)
            for name in MEMBER_NAMES:
                flagged |= raw[name] >= self.member_thresholds[name]
            return flagged.astype(np.float64)
        calibrated = {name: self._percentile(name, raw[name]) for name in MEMBER_NAMES}
        if self.rule == "max":
            return np.max(np.stack([calibrated[n] for n in MEMBER_NAMES], axis=0), axis=0)
        total = np.zeros(len(next(iter(raw.values()))), dtype=np.float64)
        for name in MEMBER_NAMES:
            total += self.weights[name] * calibrated[name]
        return total

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.score_from_raw(self.raw_member_scores(X))


def _cost_model(eval_cfg: dict[str, Any]) -> metrics.CostModel:
    cost = eval_cfg["cost"]
    cap = cost.get("missed_fraud_cost_cap")
    return metrics.CostModel(
        review_cost=float(cost["review_cost"]),
        missed_cost_cap=None if cap in (None, "none") else float(cap),
    )


def _eval_rule(
    rule: FusionRule,
    prepared: Any,
    cost_model: metrics.CostModel,
    fpr_points: list[float],
    val_fprs: list[float],
    cached: dict[str, dict[str, np.ndarray]],
) -> dict[str, Any]:
    """Select thresholds on val and evaluate both splits at every operating point."""
    val_raw = cached["val"]
    test_raw = cached["test"]
    val_scores = rule.score_from_raw(val_raw)
    test_scores = rule.score_from_raw(test_raw)
    if rule.rule == "any":
        threshold = 0.5  # score is 1.0 when any member is at its own frozen threshold
        selection = {
            "threshold": threshold,
            "strategy": "fixed_any_member_flag",
            "val_cost": cost_model.cost(prepared.y("val"), val_scores, prepared.amounts("val"),
                                        threshold),
        }
        cost_selection = {
            "threshold": threshold,
            "val_cost_mean_per_1k": selection["val_cost"]
            / max(len(val_scores), 1)
            * 1000.0,
        }
    else:
        selection = metrics.select_threshold_min_cost(
            prepared.y("val"), val_scores, prepared.amounts("val"), cost_model
        )
        selection["strategy"] = "val_min_expected_cost"
        threshold = float(selection["threshold"])
        cost_selection = selection
    points = threshold_points(
        prepared.y("val"),
        val_scores,
        prepared.amounts("val"),
        cost_model,
        val_fprs,
        cost_selection=cost_selection,
    )
    attach_test_metrics(
        points,
        prepared.y("test"),
        test_scores,
        prepared.amounts("test"),
        cost_model,
        fpr_points,
    )
    val_metrics = metrics.evaluate(
        prepared.y("val"), val_scores, prepared.amounts("val"), threshold, cost_model,
        fpr_points=fpr_points,
    )
    test_metrics = metrics.evaluate(
        prepared.y("test"), test_scores, prepared.amounts("test"), threshold, cost_model,
        fpr_points=fpr_points,
    )
    return {
        "threshold": threshold,
        "threshold_selection": selection,
        "operating_points": points,
        "val": val_metrics,
        "test": test_metrics,
    }


def _asr(
    detected_before: np.ndarray,
    scores_after: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    undetected = scores_after < threshold
    denom = int(detected_before.sum())
    return {
        "detected_before": denom,
        "n_fraud": int(len(detected_before)),
        "asr_detected": float(undetected[detected_before].mean()) if denom else float("nan"),
        "asr_all": float(undetected.mean()),
    }


def main(argv: list[str] | None = None) -> int:
    """Evaluate fusion rules on clean data and under attack."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--eval-config", default="configs/eval.yaml")
    parser.add_argument("--threat-config", default="configs/threat_model.yaml")
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    add_run_args(parser)
    args = parser.parse_args(argv)

    run_cfg = load_run_config(args.run_config, smoke=args.smoke)
    data_cfg = load_config(args.data_config)
    eval_cfg = load_config(args.eval_config)
    threat_cfg = load_config(args.threat_config)
    seed = int(run_cfg.get("seed", data_cfg.get("seed", 1337)))
    samples = int(args.samples if args.samples is not None else run_cfg["n_fraud_samples"])
    budget = int(args.budget if args.budget is not None else run_cfg["hsj_budget"])
    workers = int(args.workers if args.workers is not None else run_cfg.get("workers", 1))
    val_fprs = configured_fprs(run_cfg)
    title = "fusion"
    signature = make_signature(
        title,
        samples=samples,
        budget=budget,
        seed=seed,
        normalization="percentile_rank_vs_val_legit",
        operating_points=val_fprs,
        version=2,
    )

    results_dir, models_dir = output_paths(data_cfg, synthetic=False)
    out_path = results_dir / "fusion_results.json"
    existing, complete = load_resumable(out_path, signature)
    if complete and not args.force:
        print(f"[{title}] skip: {out_path} already complete for this config", flush=True)
        return 0

    set_global_seed(seed)
    prepared = load_prepared(data_cfg, synthetic=False)
    detectors = load_all(models_dir)
    thresholds = load_thresholds(models_dir)
    cost_model = _cost_model(eval_cfg)
    fpr_points = [float(v) for v in eval_cfg["metrics"]["fpr_points"]]

    ensemble = detectors["ensemble"]
    weights = dict(ensemble.weights)
    member_thresholds = {n: float(thresholds[n]) for n in MEMBER_NAMES}

    cached: dict[str, dict[str, np.ndarray]] = {}
    for split in ("val", "test"):
        print(f"scoring members on {split} ...", flush=True)
        X_split = prepared.X(split)
        cached[split] = {
            name: np.asarray(detectors[name].score(X_split), dtype=np.float64)
            for name in MEMBER_NAMES
        }
    legit_val = prepared.y("val") == 0
    legit_reference = {
        name: cached["val"][name][legit_val] for name in MEMBER_NAMES
    }
    rules = {
        r: FusionRule(detectors, weights, member_thresholds, r, legit_reference)
        for r in RULES
    }

    payload: dict[str, Any] = existing if existing is not None else {}
    payload.update(
        {
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "host": {"python": platform.python_version(), "platform": platform.platform()},
            "dataset": data_cfg["dataset"]["name"],
            "seed": seed,
            "members": list(MEMBER_NAMES),
            "weights": weights,
            "member_thresholds": member_thresholds,
            "calibration": {
                "method": "percentile_rank_vs_val_legit",
                "val_legit_reference_size": int(legit_val.sum()),
            },
            "operating_points": {
                "val_fprs": val_fprs,
                "threshold_selection": "validation split only (fixed val FPR + min cost)",
            },
            "config": {
                "samples": samples,
                "query_budget": budget,
                "workers": workers,
                "operating_points": val_fprs,
            },
            "attack": {
                "samples": samples,
                "query_budget": budget,
                "workers": workers,
                "whitebox_transfer_epsilon": None,
            },
            "run_signature": signature,
            "complete": False,
        }
    )
    payload.setdefault("clean", {})
    payload.setdefault("under_attack", {r: {} for r in RULES})
    for rule_name, rule in rules.items():
        if rule_name in payload["clean"] and not args.force:
            print(f"clean evaluation: {rule_name} already recorded; continuing", flush=True)
            continue
        print(f"clean evaluation: {rule_name}", flush=True)
        payload["clean"][rule_name] = _eval_rule(
            rule, prepared, cost_model, fpr_points, val_fprs, cached
        )
        write_result(out_path, payload)

    needed = any(
        key not in payload["under_attack"][rule_name]
        for rule_name in RULES
        for key in ("shared_hopskipjump_lgbm", "transfer_pgd_mlp", "adaptive_hopskipjump")
    )
    if needed or args.force:
        # Attack sample and shared black-box attack against LightGBM.
        context = build_context(
            prepared, detectors, thresholds, threat_cfg, seed=seed, max_samples=samples
        )
        print("shared black-box attack (HopSkipJump vs lgbm) ...", flush=True)
        crafted_lgbm, diag_lgbm = hopskipjump(
            context.space,
            context.u_origin,
            extractor=context.extractor,
            scorer=detectors["lgbm"].score,
            threshold=float(thresholds["lgbm"]),
            query_budget=budget,
            workers=workers,
        )
        features_lgbm = context.extractor(context.space.decode(crafted_lgbm))
        raw_lgbm = rules["weighted"].raw_member_scores(features_lgbm)
        payload["blackbox_diagnostics"] = {
            "queries_total": diag_lgbm["queries_total"],
            "queries_per_sample": diag_lgbm["queries_per_sample"],
        }

        # White-box transfer: PGD on the MLP at the median epsilon.
        print("white-box transfer attack (PGD on MLP) ...", flush=True)
        grid = threat_cfg["budget"]["epsilon_grid"]
        eps = float(grid[len(grid) // 2])
        payload["attack"]["whitebox_transfer_epsilon"] = eps
        torch.manual_seed(seed)
        u_tensor = torch.from_numpy(context.u_origin)
        loss_fn = build_loss(context.space, context.constants_torch, detectors["mlp"])
        outcome = pgd(
            loss_fn,
            u_tensor,
            eps,
            steps=int(threat_cfg["budget"]["pgd_steps"]),
            step_size=min(float(threat_cfg["budget"]["pgd_step_size"]), eps / 2),
        )
        features_pgd = context.extractor(context.space.decode(outcome.u))
        raw_pgd = rules["weighted"].raw_member_scores(features_pgd)
        test_features = prepared.features.loc[
            context.txn_ids, list(FEATURE_ORDER)
        ].to_numpy(dtype=np.float32)
        raw_before = rules["weighted"].raw_member_scores(test_features)

        for rule_name, rule in rules.items():
            threshold = float(payload["clean"][rule_name]["threshold"])
            points = payload["clean"][rule_name]["operating_points"]
            before_scores = rule.score_from_raw(raw_before)
            before = before_scores >= threshold
            entry = payload["under_attack"][rule_name]
            if "shared_hopskipjump_lgbm" not in entry or args.force:
                lgbm_scores = rule.score_from_raw(raw_lgbm)
                entry["shared_hopskipjump_lgbm"] = {
                    **_asr(before, lgbm_scores, threshold),
                    "asr_by_operating_point": asr_points(before_scores, lgbm_scores, points),
                    "queries_per_sample": diag_lgbm["queries_per_sample"],
                }
                write_result(out_path, payload)
            if "transfer_pgd_mlp" not in entry or args.force:
                pgd_scores = rule.score_from_raw(raw_pgd)
                entry["transfer_pgd_mlp"] = {
                    **_asr(before, pgd_scores, threshold),
                    "asr_by_operating_point": asr_points(before_scores, pgd_scores, points),
                    "epsilon": eps,
                }
                write_result(out_path, payload)
            if "adaptive_hopskipjump" in entry and not args.force:
                continue
            # Adaptive HopSkipJump: the oracle is this fusion rule itself.
            print(f"adaptive HopSkipJump vs {rule_name} ...", flush=True)
            fused_context = build_context(
                prepared,
                {"ensemble": rule},
                ThresholdBundle({"ensemble": threshold}),
                threat_cfg,
                seed=seed,
                max_samples=samples,
            )
            crafted, diagnostics = hopskipjump(
                fused_context.space,
                fused_context.u_origin,
                extractor=fused_context.extractor,
                scorer=rule.score,
                threshold=threshold,
                query_budget=budget,
                workers=workers,
            )
            after_scores = rule.score(
                fused_context.extractor(fused_context.space.decode(crafted))
            )
            entry["adaptive_hopskipjump"] = {
                **_asr(fused_context.detected_before["ensemble"], after_scores, threshold),
                "asr_by_operating_point": asr_points(before_scores, after_scores, points),
                "queries_per_sample": diagnostics["queries_per_sample"],
                "queries_total": diagnostics["queries_total"],
                "threshold": threshold,
            }
            write_result(out_path, payload)

    payload["complete"] = True
    write_result(out_path, payload)
    print(f"wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
