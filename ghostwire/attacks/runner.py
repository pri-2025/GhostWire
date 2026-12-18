"""Attack orchestration and attack-evaluation reporting.

Everything in this module runs *after* the frozen thresholds exist. It is the only
place that knows which rows are fraud, and it never feeds that information to a
detector: detectors receive engineered features only.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ghostwire.attacks.blackbox import hopskipjump
from ghostwire.attacks.constraints import ThreatModel, batch_violations
from ghostwire.attacks.extract import FeatureExtractor
from ghostwire.attacks.gradient import attack_summary, build_loss, fgsm, pgd
from ghostwire.attacks.space import AttackSpace
from ghostwire.data.prepare import PreparedData
from ghostwire.eval.plots import save_json
from ghostwire.eval.render import render_attack_tables
from ghostwire.features.differentiable import HistoryConstants
from ghostwire.features.registry import FEATURE_ORDER
from ghostwire.models.base import Detector, ThresholdBundle
from ghostwire.models.registry import git_commit
from ghostwire.paths import ensure_dir, project_path

#: Detectors whose thresholded decision is attacked. The MLP is both a target and the
#: surrogate the white-box attacks differentiate through, so its own ASR is the
#: upper bound on what the gradient attacks can achieve.
TARGETS: tuple[str, ...] = ("lgbm", "mlp", "autoencoder", "isolation_forest", "ensemble")


@dataclass
class AttackContext:
    """Shared state for one attack run."""

    prepared: PreparedData
    detectors: dict[str, Detector]
    thresholds: ThresholdBundle
    threat_model: ThreatModel
    space: AttackSpace
    extractor: FeatureExtractor
    u_origin: np.ndarray
    originals: list[dict[str, Any]]
    detected_before: dict[str, np.ndarray]
    y_all: np.ndarray
    n_fraud: int
    txn_ids: np.ndarray

    @property
    def constants_torch(self) -> HistoryConstants:
        """History constants for the (repaired) origin, used by gradient attacks."""
        return HistoryConstants.from_records(self.extractor.constants_batch(self.originals))


def select_fraud_rows(
    prepared: PreparedData, split: str = "test", max_samples: int | None = None
) -> pd.DataFrame:
    """Deterministic selection of fraud rows from one split."""
    frame = prepared.raw_split(split)
    fraud = frame.loc[frame["isFraud"] == 1].sort_values("txn_id")
    if max_samples is not None and len(fraud) > max_samples:
        # Deterministic stride sample: no RNG, reproducible on every host.
        index = np.linspace(0, len(fraud) - 1, num=max_samples).round().astype(int)
        fraud = fraud.iloc[np.unique(index)]
    return fraud.reset_index(drop=True)


def build_context(
    prepared: PreparedData,
    detectors: dict[str, Detector],
    thresholds: ThresholdBundle,
    threat_cfg: dict[str, Any],
    *,
    seed: int = 1337,
    max_samples: int | None = None,
    split: str = "test",
) -> AttackContext:
    """Prepare the attack space and the pre-attack detection masks."""
    fraud = select_fraud_rows(prepared, split, max_samples)
    if fraud.empty:
        raise RuntimeError("no fraud rows in the test split; cannot run attacks")
    tm = ThreatModel.from_config(threat_cfg, seed=seed)
    space = AttackSpace(fraud.loc[:, ["step", "type", "amount", "nameOrig", "oldbalanceOrg",
                                      "newbalanceOrig", "nameDest", "oldbalanceDest",
                                      "newbalanceDest", "isFraud", "txn_id"]].copy(), tm)
    extractor = FeatureExtractor(prepared.history, window=prepared.history.window)
    u_origin = space.encode_origin()

    stored = prepared.features.loc[fraud["txn_id"].to_numpy(), list(FEATURE_ORDER)].to_numpy(
        dtype=np.float32
    )
    active_targets = tuple(name for name in TARGETS if name in detectors)
    detected_before = {
        name: detectors[name].score(stored) >= thresholds[name] for name in active_targets
    }
    return AttackContext(
        prepared=prepared,
        detectors=detectors,
        thresholds=thresholds,
        threat_model=tm,
        space=space,
        extractor=extractor,
        u_origin=u_origin,
        originals=space.originals(),
        detected_before=detected_before,
        y_all=np.ones(len(fraud), dtype=np.int8),
        n_fraud=int(len(fraud)),
        txn_ids=fraud["txn_id"].to_numpy(),
    )


def score_coordinates(context: AttackContext, u: np.ndarray) -> dict[str, np.ndarray]:
    """Decode, re-extract features and score with every target detector."""
    records = context.space.decode(u)
    features = context.extractor(records)
    return {name: context.detectors[name].score(features) for name in context.detected_before}


def _point(
    context: AttackContext,
    scores: dict[str, np.ndarray],
    target: str,
    *,
    attack: str,
    budget: str,
    extra: dict[str, Any],
) -> dict[str, Any]:
    """One ASR datapoint for one target."""
    threshold = context.thresholds[target]
    undetected_after = scores[target] < threshold
    detected = context.detected_before[target]
    denominator = int(detected.sum())
    return {
        "attack": attack,
        "budget": budget,
        "asr_detected": (
            float(undetected_after[detected].mean()) if denominator else float("nan")
        ),
        "asr_all": float(undetected_after.mean()),
        "detected_before": denominator,
        "n_fraud": context.n_fraud,
        "mean_score": float(np.mean(scores[target])),
        "threshold": float(threshold),
        **extra,
    }


def _violations(context: AttackContext, u: np.ndarray) -> int:
    return batch_violations(context.originals, context.space.decode(u), context.threat_model)


def run_attacks(
    prepared: PreparedData,
    detectors: dict[str, Detector],
    thresholds: ThresholdBundle,
    threat_cfg: dict[str, Any],
    *,
    results_dir: str | Path | None = None,
    seed: int = 1337,
    dataset_name: str = "paysim1",
    blackbox_max_samples: int | None = None,
    blackbox_workers: int = 1,
) -> dict[str, Any]:
    """Run the full attack suite and write ``results/attack_results.json``."""
    torch.manual_seed(seed)
    results_root = ensure_dir(results_dir or project_path("results"))
    full = build_context(prepared, detectors, thresholds, threat_cfg, seed=seed)
    mlp = detectors["mlp"]
    autoencoder = detectors["autoencoder"]

    points: dict[str, list[dict[str, Any]]] = {name: [] for name in TARGETS}
    diagnostics: dict[str, Any] = {}
    losses: dict[str, Any] = {}

    def record(scores: dict[str, np.ndarray], attack: str, budget: str, extra: dict[str, Any]):
        for target in TARGETS:
            points[target].append(
                _point(full, scores, target, attack=attack, budget=budget, extra=extra)
            )

    # ---------------------------------------------------------------- repair only
    baseline_scores = score_coordinates(full, full.u_origin)
    record(
        baseline_scores,
        "repair_only",
        "eps=0",
        {"constraint_violations": _violations(full, full.u_origin)},
    )

    # --------------------------------------------------------------- surrogate
    surrogate = full.constants_torch
    u_tensor = torch.from_numpy(full.u_origin)

    classifier_loss = build_loss(full.space, surrogate, mlp)
    adaptive_losses = {
        weight: build_loss(full.space, surrogate, mlp, autoencoder=autoencoder,
                           adaptive_weight=weight)
        for weight in full.threat_model.adaptive_weights
    }

    # -------------------------------------------------------------------- FGSM
    for epsilon in full.threat_model.epsilon_grid:
        outcome = fgsm(classifier_loss, u_tensor, epsilon)
        scores = score_coordinates(full, outcome.u)
        record(
            scores,
            "fgsm_mlp",
            f"eps={epsilon:g}",
            {
                "epsilon": epsilon,
                "constraint_violations": _violations(full, outcome.u),
                **attack_summary(outcome),
            },
        )
        losses[f"fgsm_eps{epsilon:g}"] = attack_summary(outcome)

    # --------------------------------------------------------------------- PGD
    for epsilon in full.threat_model.epsilon_grid:
        outcome = pgd(
            classifier_loss,
            u_tensor,
            epsilon,
            steps=full.threat_model.pgd_steps,
            step_size=min(full.threat_model.pgd_step_size, epsilon / 2),
        )
        scores = score_coordinates(full, outcome.u)
        record(
            scores,
            "pgd_mlp",
            f"eps={epsilon:g}",
            {
                "epsilon": epsilon,
                "constraint_violations": _violations(full, outcome.u),
                **attack_summary(outcome),
            },
        )
        diagnostics[f"pgd_eps{epsilon:g}"] = {
            "loss_history": outcome.loss_history,
            "linf": outcome.mean_linf_shift,
        }

    # -------------------------------------------------------- adaptive PGD
    for weight in full.threat_model.adaptive_weights:
        for epsilon in full.threat_model.epsilon_grid:
            outcome = pgd(
                adaptive_losses[weight],
                u_tensor,
                epsilon,
                steps=full.threat_model.pgd_steps,
                step_size=min(full.threat_model.pgd_step_size, epsilon / 2),
            )
            scores = score_coordinates(full, outcome.u)
            record(
                scores,
                "adaptive_pgd",
                f"eps={epsilon:g},w={weight:g}",
                {
                    "epsilon": epsilon,
                    "adaptive_weight": weight,
                    "constraint_violations": _violations(full, outcome.u),
                    **attack_summary(outcome),
                },
            )

    # ------------------------------------------------------- black-box HSJ
    blackbox = build_context(
        prepared, detectors, thresholds, threat_cfg, seed=seed, max_samples=blackbox_max_samples
    )
    if blackbox.n_fraud < 3:
        diagnostics["blackbox"] = {
            "skipped": f"only {blackbox.n_fraud} fraud samples; need at least 3"
        }
    else:
        lgbm_scorer = detectors["lgbm"].score
        for budget in full.threat_model.query_budgets:
            try:
                adversarial, hsj_diag = hopskipjump(
                    blackbox.space,
                    blackbox.u_origin,
                    extractor=blackbox.extractor,
                    scorer=lgbm_scorer,
                    threshold=float(thresholds["lgbm"]),
                    query_budget=budget,
                    workers=blackbox_workers,
                )
            except Exception as error:  # noqa: BLE001 - reported, never hidden
                diagnostics.setdefault("blackbox_errors", []).append(
                    {"budget": budget, "error": f"{type(error).__name__}: {error}"}
                )
                continue
            scores = score_coordinates(blackbox, adversarial)
            threshold_note = {
                "constraint_violations": _violations(blackbox, adversarial),
                "query_budget": budget,
                "queries_total": hsj_diag["queries_total"],
                "queries_per_sample": hsj_diag["queries_per_sample"],
                "n_fraud": blackbox.n_fraud,
            }
            for target in TARGETS:
                point = _point(
                    blackbox, scores, target, attack="hopskipjump_lgbm",
                    budget=f"queries={budget}", extra=threshold_note,
                )
                points[target].append(point)
            diagnostics[f"hsj_{budget}"] = hsj_diag

    # ----------------------------------------------------------- transfer
    transfer_eps = full.threat_model.epsilon_grid[len(full.threat_model.epsilon_grid) // 2]
    transfer_outcome = pgd(
        classifier_loss,
        u_tensor,
        transfer_eps,
        steps=full.threat_model.pgd_steps,
        step_size=min(full.threat_model.pgd_step_size, transfer_eps / 2),
    )
    transfer_scores = score_coordinates(full, transfer_outcome.u)
    for target in ("lgbm", "ensemble"):
        points[target].append(
            _point(
                full,
                transfer_scores,
                target,
                attack="transfer_mlp_to_tree",
                budget=f"eps={transfer_eps:g}",
                extra={
                    "epsilon": transfer_eps,
                    "constraint_violations": _violations(full, transfer_outcome.u),
                },
            )
        )

    payload: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "host": {"python": platform.python_version(), "platform": platform.platform()},
        "meta": {
            "dataset": dataset_name,
            "n_fraud_attacked": full.n_fraud,
            "blackbox_n_fraud_attacked": blackbox.n_fraud,
            "seed": seed,
            "threat_model": threat_cfg.get("name", "unnamed"),
            "budget_summary": full.space.bounds_summary(),
            "epsilon_grid": list(full.threat_model.epsilon_grid),
            "query_budgets": list(full.threat_model.query_budgets),
            "pgd_steps": full.threat_model.pgd_steps,
        },
        "thresholds": dict(thresholds.thresholds),
        "detected_before": {name: int(mask.sum()) for name, mask in full.detected_before.items()},
        "targets": {
            name: {
                "points": points[name],
                "kind": detectors[name].kind,
            }
            for name in TARGETS
        },
        "diagnostics": diagnostics,
        "losses": losses,
    }

    save_json(payload, results_root / "attack_results.json")
    _plot_attacks(payload, results_root)
    tables_dir = ensure_dir(results_root / "tables")
    for filename, markdown in render_attack_tables(payload).items():
        (tables_dir / filename).write_text(markdown, encoding="utf-8")
    return payload


def _plot_attacks(payload: dict[str, Any], results_root: Any) -> None:
    """ASR-vs-epsilon and ASR-vs-query plots from the results payload."""
    from ghostwire.eval.plots import plot_curve_over_budget

    epsilon_series: dict[str, dict[float, float]] = {}
    query_series: dict[str, dict[float, float]] = {}
    for target, record in payload["targets"].items():
        eps_points: dict[float, float] = {}
        query_points: dict[float, float] = {}
        for point in record["points"]:
            if point["attack"] == "pgd_mlp":
                eps_points[float(point["epsilon"])] = point["asr_detected"]
            if point["attack"] == "hopskipjump_lgbm":
                query_points[float(point["query_budget"])] = point["asr_detected"]
        if eps_points:
            epsilon_series[target] = eps_points
        if query_points:
            query_series[target] = query_points
    if epsilon_series:
        plot_curve_over_budget(
            epsilon_series,
            results_root / "plots" / "asr_vs_epsilon.png",
            xlabel="L-infinity budget (normalised raw space)",
            ylabel="Attack success rate (detected frauds)",
            title="Evasion vs perturbation budget",
        )
    if query_series:
        plot_curve_over_budget(
            query_series,
            results_root / "plots" / "asr_vs_queries.png",
            xlabel="Query budget per sample",
            ylabel="Attack success rate (detected frauds)",
            title="Evasion vs query budget (HopSkipJump)",
        )
