"""Markdown renderers for the Phase 2 result files.

Like :mod:`ghostwire.eval.render`, every number printed here is read from a
results JSON payload; nothing is typed in by hand.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ghostwire.eval.render import _fmt, _fmt_pct, render_defence_table


def _table(headers: list[str], rows: list[list[str]], aligns: list[str] | None = None) -> str:
    """Simple markdown table helper."""
    header = "| " + " | ".join(headers) + " |"
    if aligns is None:
        aligns = ["---"] * len(headers)
    divider = "| " + " | ".join(aligns) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header, divider, *body])


def render_validity_tables(payload: dict[str, Any]) -> dict[str, str]:
    """Leakage audit, ablations and per-model FPR / decision drivers."""
    base = payload["baseline_lgbm"]
    null = payload["top_feature_nulled_at_inference"]
    null_table = _table(
        ["Setting", "PR-AUC", "ROC-AUC", "Recall @ 1% FPR"],
        [
            ["Full model", _fmt(base["pr_auc"]), _fmt(base["roc_auc"]),
             _fmt(base["recall_at_1pct_fpr"])],
            [f"Top feature nulled at inference ({null['feature']})",
             _fmt(null["pr_auc"]), _fmt(null["roc_auc"]),
             _fmt(null["recall_at_1pct_fpr"])],
        ],
        ["---", "---:", "---:", "---:"],
    )
    ablation_rows = [
        [
            row["feature"],
            _fmt(row["pr_auc"]),
            _fmt(row["recall_at_1pct_fpr"]),
            _fmt(row["delta_pr_auc_vs_baseline"]),
            _fmt(row["delta_recall_at_1pct_fpr_vs_baseline"]),
        ]
        for row in payload["top5_retrain_ablations"]
    ]
    ablation_table = _table(
        ["Feature removed (retrained)", "Test PR-AUC", "Test recall @ 1% FPR",
         "Delta PR-AUC vs baseline", "Delta recall @ 1% FPR vs baseline"],
        ablation_rows,
        ["---", "---:", "---:", "---:", "---:"],
    )
    diag_rows = []
    for name, record in payload["model_diagnostics"].items():
        drivers = ", ".join(row["feature"] for row in record["top_drivers"][:5])
        diag_rows.append([
            name,
            _fmt(record["fpr_at_frozen_threshold"]),
            _fmt(record["threshold"], 6),
            _fmt(record["test_recall"]),
            _fmt(record["test_precision"]),
            drivers,
        ])
    diag_table = _table(
        ["Detector", "FPR at frozen threshold", "Threshold", "Test recall",
         "Test precision", "Top 5 decision drivers (PR-AUC drop)"],
        diag_rows,
        ["---", "---:", "---:", "---:", "---:", "---"],
    )
    md = (
        "## Validity audit: leakage and decision drivers\n\n"
        "Feature importance is LightGBM gain on the trained model. Ablations retrain "
        "the same configuration with one top-5 feature removed.\n\n"
        f"{null_table}\n\n{ablation_table}\n\n{diag_table}\n"
    )
    return {"validity_audit.md": md}


def render_utility_table(payload: dict[str, Any]) -> dict[str, str]:
    """ASR with and without the fraud-utility constraint, side by side."""
    constrained = payload["variants"]["constrained"]["targets"]
    unconstrained = payload["variants"]["unconstrained"]["targets"]
    rows: list[list[str]] = []
    for target, points in unconstrained.items():
        const_map = {(p["attack"], p["budget"]): p for p in constrained.get(target, [])}
        for point in points:
            other = const_map.get((point["attack"], point["budget"]))
            rows.append([
                target,
                point["attack"],
                point["budget"],
                _fmt_pct(point["asr_detected"]),
                _fmt_pct(point["asr_utility_valid_detected"]),
                _fmt_pct(other["asr_detected"]) if other else "n/a",
            ])
    utility = payload["fraud_utility"]
    md = (
        "## Fraud-utility constraint: ASR with and without the floor\n\n"
        f"Utility floor: keep >= {_fmt(utility.get('min_amount_ratio'))} of the original "
        f"amount and keep the original transaction type "
        f"(`keep_original_type={utility.get('keep_original_type')}`). "
        f"{payload['samples']:,} test frauds per variant; black-box budgets "
        f"{payload['query_budgets']}. \"Utility-valid\" counts an evasion only when it "
        "also satisfies the floor.\n\n"
        + _table(
            ["Target", "Attack", "Budget", "ASR no constraint",
             "ASR no constraint but utility-valid", "ASR constrained"],
            rows,
            ["---", "---", "---", "---:", "---:", "---:"],
        )
        + "\n"
    )
    return {"utility_attack.md": md}


def render_seed_table(payload: dict[str, Any]) -> dict[str, str]:
    """Mean and 95% CI across attack seeds for every ASR number."""
    rows = []
    for record in payload["aggregate"].values():
        det = record["asr_detected"]
        all_ = record["asr_all"]
        rows.append([
            record["target"],
            record["attack"],
            record["budget"],
            _fmt_pct(det["mean"]),
            f"[{_fmt_pct(det['ci95_low'])}, {_fmt_pct(det['ci95_high'])}]",
            _fmt_pct(all_["mean"]),
            f"[{_fmt_pct(all_['ci95_low'])}, {_fmt_pct(all_['ci95_high'])}]",
            ", ".join(_fmt_pct(v) for v in det["values"]),
        ])
    md = (
        "## Seed sensitivity: mean and 95% CI of every ASR\n\n"
        f"Seeds: {payload['seeds']}; {payload['samples']:,} test frauds; "
        f"black-box budgets {payload['query_budgets']}. The 95% CI is a t-interval "
        "across seeds.\n\n"
        + _table(
            ["Target", "Attack", "Budget", "Mean ASR detected", "95% CI",
             "Mean ASR all", "95% CI", "Per-seed ASR detected"],
            rows,
            ["---", "---", "---", "---:", "---:", "---:", "---:", "---"],
        )
        + "\n"
    )
    return {"seed_sensitivity.md": md}


def render_fusion_table(payload: dict[str, Any]) -> dict[str, str]:
    """Clean and attacked performance of the three fusion rules."""
    clean_rows = []
    for rule, record in payload["clean"].items():
        test = record["test"]
        clean_rows.append([
            rule,
            _fmt(record["threshold"], 6),
            _fmt(test["pr_auc"]),
            _fmt(test["recall"]),
            _fmt(test["realised_fpr"]),
            _fmt(test["precision"]),
            _fmt(test["cost_per_1k"], 2),
        ])
    attack_rows = []
    for rule, records in payload["under_attack"].items():
        for attack, point in records.items():
            attack_rows.append([
                rule,
                attack,
                _fmt_pct(point["asr_detected"]),
                _fmt_pct(point["asr_all"]),
                f"{point['detected_before']:,} / {point['n_fraud']:,}",
                _fmt(point.get("queries_per_sample", 0.0), 1),
            ])
    md = (
        "## Ensemble fusion rules\n\n"
        + _table(
            ["Rule", "Threshold", "Test PR-AUC", "Test recall", "Test FPR",
             "Test precision", "Test cost / 1k"],
            clean_rows,
            ["---", "---:", "---:", "---:", "---:", "---:", "---:"],
        )
        + "\n\n"
        + _table(
            ["Rule", "Attack", "ASR detected", "ASR all", "Detected before",
             "Queries / sample"],
            attack_rows,
            ["---", "---", "---:", "---:", "---:", "---:"],
        )
        + "\n"
    )
    return {"fusion_rules.md": md}


def render_monitor_table(payload: dict[str, Any]) -> dict[str, str]:
    """Query-probing monitor: FPR, detection, ASR and spreading cost."""
    legit = payload["legit_replay"]
    hsj = payload["hopskipjump"]
    legit_rows = legit.get("replayed_rows", legit.get("queries"))
    legit_total = legit.get("legit_rows_total")
    legit_label = f"{legit_rows:,} rows"
    if legit_total is not None and legit_rows != legit_total:
        legit_label += f" of {legit_total:,}"
    rows = [
        ["Legitimate replay (test)", legit_label, "-", "-",
         _fmt_pct(legit["identity_flag_rate"]), _fmt_pct(legit["row_flag_rate"]),
         f"{legit['blocked_queries']:,} / {legit['queries']:,}"],
    ]
    for label, key in (("Unmonitored", "unmonitored"),
                       ("Monitored (one account)", "monitored"),
                       ("Monitoring + spreading", "adaptive_spreading")):
        if key in hsj:
            record = hsj[key]
            rows.append([
                f"HopSkipJump {label}",
                f"{record['n_fraud']:,}" if "n_fraud" in record else "-",
                _fmt_pct(record["asr_detected"]),
                _fmt(record.get("detection_rate_runs", float("nan"))),
                "-",
                "-",
                f"{record.get('blocked_queries', 0):,}",
            ])
        else:
            rows.append([
                f"HopSkipJump {label}",
                "-",
                "-",
                "-",
                "-",
                "-",
                "-",
            ])
    config = payload.get("config", {})
    sizes_note = ""
    if config:
        sizes_note = (
            f"Sample sizes: legitimate replay subsamples whole account histories up to "
            f"{config.get('legit_replay_queries', 0):,} queries; unmonitored HopSkipJump uses "
            f"{config.get('samples', 0):,} frauds, monitored uses "
            f"{config.get('monitored_samples', 0):,}, spreading uses "
            f"{config.get('spreading_samples', 0):,}.\n\n"
        )
    if "adaptive_spreading" in hsj:
        spread = hsj["adaptive_spreading"]
        md = (
            "## Query-probing detector\n\n"
            f"Window {payload['monitor']['window']} queries, near-duplicate L2 distance "
            f"< {payload['monitor']['duplicate_distance']} in standardised feature space, "
            f"flag at >= {payload['monitor']['min_near_duplicates']} close earlier queries, "
            f"action `{payload['monitor']['action']}`.\n\n"
            + sizes_note
            + _table(
                ["Setting", "Samples", "ASR detected", "Run detection rate", "Identity flag rate",
                 "Row flag rate", "Blocked queries"],
                rows,
                ["---", "---:", "---:", "---:", "---:", "---:", "---"],
            )
            + "\n\nSpreading attacker cost: "
            + f"{_fmt(spread['identities_per_sample_mean'], 2)} identities per transaction "
            + f"({_fmt(spread['identities_per_evasion_mean'], 2)} per evasion, "
            + f"{_fmt(spread['identities_per_1000_frauds'], 1)} per 1,000 frauds; "
            + f"quota {spread['quota_queries_per_identity']} queries per identity).\n"
        )
    else:
        md = (
            "## Query-probing detector\n\n"
            f"Window {payload['monitor']['window']} queries, near-duplicate L2 distance "
            f"< {payload['monitor']['duplicate_distance']} in standardised feature space, "
            f"flag at >= {payload['monitor']['min_near_duplicates']} close earlier queries, "
            f"action `{payload['monitor']['action']}`.\n\n"
            + sizes_note
            + _table(
                ["Setting", "Samples", "ASR detected", "Run detection rate", "Identity flag rate",
                 "Row flag rate", "Blocked queries"],
                rows,
                ["---", "---:", "---:", "---:", "---:", "---:", "---"],
            )
            + "\n\n(Query monitor data incomplete - run with --force to recompute)"
        )
    return {"query_monitor.md": md}


def render_iterative_table(payload: dict[str, Any]) -> dict[str, str]:
    """Iterative adversarial training vs clean and the 1k-row slice."""
    rows = []
    rounds = payload.get("config", {}).get("rounds")
    slice_label = payload.get("one_round_1000", {}).get("label", "Single-round slice")
    iter_label = f"Iterative ({rounds} rounds)" if rounds else "Iterative"
    for key, label in (("clean", "Clean LightGBM"),
                       ("one_round_1000", slice_label),
                       ("iterative", iter_label)):
        record = payload[key]
        test = record["test"]
        attack = record["attack"]
        breakdown = record["cost_breakdown_test"]
        rows.append([
            label,
            _fmt(record["threshold"], 6),
            _fmt(test["recall"]),
            _fmt(test["realised_fpr"]),
            _fmt(test["precision"]),
            _fmt(test["cost_per_1k"], 2),
            f"{breakdown['fp']:,} / {breakdown['fn']:,}",
            _fmt(breakdown["review_cost"], 2),
            _fmt(breakdown["missed_amount_sum_capped"], 2),
            _fmt_pct(attack["asr_detected"]),
        ])
    round_rows = [
        [str(r["round"]), f"{r['cumulative_evasions']:,}", f"{r['augmented_fit_rows']:,}",
         f"{r['augmented_fit_frauds']:,}", _fmt(r["threshold"], 6),
         _fmt(r["threshold_selection"]["val_cost_mean_per_1k"], 2)]
        for r in payload["rounds"]
    ]
    hist = payload.get("historical_1000_row_slice", {})
    hist_md = ""
    if hist:
        hist_md = (
            "\nEarlier published 1,000-row slice (from `results/defence_results.json`): "
            f"test cost / 1k moved {_fmt(hist['before_test_cost_per_1k'], 2)} -> "
            f"{_fmt(hist['after_test_cost_per_1k'], 2)}; missed frauds "
            f"{hist['before_test_confusion']['fn']} -> {hist['after_test_confusion']['fn']}; "
            f"false alarms {hist['before_test_confusion']['fp']} -> "
            f"{hist['after_test_confusion']['fp']}; ASR detected "
            f"{_fmt_pct(hist['before_asr_detected'])} -> "
            f"{_fmt_pct(hist['after_asr_detected'])}.\n"
        )
    md = (
        "## Iterative adversarial training\n\n"
        + _table(
            ["Model", "Threshold", "Test recall", "Test FPR", "Test precision",
             "Test cost / 1k", "FP / FN", "Review cost", "Missed-amount cost (capped)",
             "ASR detected"],
            rows,
            ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:",
             "---:", "---:"],
        )
        + "\n\n"
        + _table(
            ["Round", "Cumulative evasions", "Fit rows", "Fit frauds", "Threshold",
             "Val cost / 1k"],
            round_rows,
            ["---", "---:", "---:", "---:", "---:", "---:"],
        )
        + "\n"
        + hist_md
    )
    return {"iterative_training.md": md}


def render_hardening_table(payload: dict[str, Any]) -> dict[str, str]:
    """Attacker-feature ranking and robustness/accuracy tradeoff."""
    ranking_rows = [
        [row["feature"], _fmt(row["mean_abs_score_change"]),
         _fmt(row["median_abs_score_change"]), _fmt(row["legit_median"])]
        for row in payload["feature_ranking"][:10]
    ]
    variant_rows = []
    for label, record in [("clean", payload["clean"]), *payload["hardened"].items()]:
        test = record["test"]
        attack = record["attack"]
        variant_rows.append([
            label,
            _fmt(record["threshold"], 6),
            _fmt(test["recall"]),
            _fmt(test["realised_fpr"]),
            _fmt(test["precision"]),
            _fmt(test["cost_per_1k"], 2),
            _fmt_pct(attack["asr_detected"]),
        ])
    md = (
        "## Feature hardening\n\n"
        + _table(
            ["Mutable feature", "Mean |score change|", "Median |score change|",
             "Legitimate median"],
            ranking_rows,
            ["---", "---:", "---:", "---:"],
        )
        + "\n\n"
        + _table(
            ["Variant", "Threshold", "Test recall", "Test FPR", "Test precision",
             "Test cost / 1k", "Adaptive ASR detected"],
            variant_rows,
            ["---", "---:", "---:", "---:", "---:", "---:", "---:"],
        )
        + "\n"
    )
    return {"feature_hardening.md": md}


def render_poisoning_table(payload: dict[str, Any]) -> dict[str, str]:
    """Label-flip and backdoor poisoning before/after outlier filtering."""
    rows = []
    for label, record in payload["scenarios"].items():
        clean = record["clean"]["test"]
        attack = record["attack"]
        backdoor = record["backdoor"]
        defended = record["defence_outlier_filter"]
        d_test = defended["test"]
        rows.append([
            label,
            _fmt(clean["recall"]),
            _fmt(clean["precision"]),
            _fmt(clean["realised_fpr"]),
            _fmt(clean["cost_per_1k"], 2),
            _fmt_pct(attack["asr_detected"]),
            _fmt_pct(backdoor["backdoor_bypass_rate_all"]),
            f"{defended['removed']['removed_total']:,}",
            _fmt(d_test["recall"]),
            _fmt(d_test["cost_per_1k"], 2),
            _fmt_pct(defended["attack"]["asr_detected"]),
            _fmt_pct(defended["backdoor"]["backdoor_bypass_rate_all"]),
        ])
    md = (
        "## Poisoning (label-flip and backdoor)\n\n"
        f"Trigger: {payload['trigger']}. Defence: {payload['defence_filter']['rule']}.\n\n"
        + _table(
            ["Scenario", "Clean recall", "Clean precision", "Clean FPR", "Clean cost / 1k",
             "Adaptive ASR", "Backdoor bypass (all)", "Rows removed", "Filtered recall",
             "Filtered cost / 1k", "Filtered ASR", "Filtered backdoor bypass"],
            rows,
            ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:",
             "---:", "---:", "---:", "---:"],
        )
        + "\n"
    )
    return {"poisoning.md": md}


def _strip_title(markdown: str) -> str:
    """Drop the leading markdown heading so a table can sit under a new heading."""
    lines = markdown.strip().splitlines()
    while lines and lines[0].startswith("#"):
        lines.pop(0)
        while lines and not lines[0].strip():
            lines.pop(0)
    return "\n".join(lines)


def _as_tables(rendered: dict[str, str] | str) -> dict[str, str]:
    return rendered if isinstance(rendered, dict) else {"defence_results.md": rendered}


# Phase 2 stages shown in the generated Defences section, in README order.
DEFENCE_STAGES: tuple[tuple[str, str, str, Callable[[dict[str, Any]], Any]], ...] = (
    ("validity", "Validity audit", "validity_results.json", render_validity_tables),
    (
        "utility_attack",
        "Fraud-utility constraint",
        "utility_attack_results.json",
        render_utility_table,
    ),
    ("seed_sensitivity", "Seed sensitivity", "seed_sensitivity_results.json", render_seed_table),
    ("fusion", "Ensemble fusion rules", "fusion_results.json", render_fusion_table),
    (
        "query_monitor",
        "Query-probing detector",
        "query_monitor_results.json",
        render_monitor_table,
    ),
    (
        "iterative_training",
        "Iterative adversarial training",
        "iterative_training_results.json",
        render_iterative_table,
    ),
    (
        "feature_hardening",
        "Feature hardening",
        "feature_hardening_results.json",
        render_hardening_table,
    ),
    (
        "poisoning",
        "Poisoning (label-flip and backdoor)",
        "poisoning_results.json",
        render_poisoning_table,
    ),
    (
        "adversarial_training",
        "Adversarial training slice (legacy Phase 2)",
        "defence_results.json",
        render_defence_table,
    ),
)

STAGE_TABLE_FILES: dict[str, tuple[str, ...]] = {
    "validity": ("validity_audit.md",),
    "utility_attack": ("utility_attack.md",),
    "seed_sensitivity": ("seed_sensitivity.md",),
    "fusion": ("fusion_rules.md",),
    "query_monitor": ("query_monitor.md",),
    "iterative_training": ("iterative_training.md",),
    "feature_hardening": ("feature_hardening.md",),
    "poisoning": ("poisoning.md",),
    "adversarial_training": ("defence_results.md",),
}


def render_defences_section(results_dir: Path) -> str:
    """Build the README Defences section from result files only.

    Every stage with a result JSON shows its generated table. A missing result
    file is reported as "not yet run".
    """
    parts = [
        "## Defences (Phase 2)",
        "",
        "Generated by `scripts/render_results.py` from the JSON files in `results/`. "
        "A stage with no result file is marked \"not yet run\".",
    ]
    for _key, title, filename, renderer in DEFENCE_STAGES:
        path = Path(results_dir) / filename
        parts += ["", f"### {title}", ""]
        if not path.exists():
            parts.append(f"not yet run (missing `results/{filename}`).")
            continue
        payload = json.loads(path.read_text("utf-8"))
        tables = _as_tables(renderer(payload))
        parts.append("\n\n".join(_strip_title(md) for md in tables.values()))
    return "\n".join(parts).strip() + "\n"
