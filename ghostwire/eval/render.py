"""Render result JSON into markdown. This is the only place numbers reach docs."""

from __future__ import annotations

from typing import Any

FLOAT = "{:.4f}"


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if value != value:  # NaN
            return "n/a"
        return f"{value:.{digits}f}"
    return str(value)


def _fmt_pct(value: Any, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "n/a"
    return f"{float(value) * 100:.{digits}f}%"


def render_baseline_tables(payload: dict[str, Any]) -> dict[str, str]:
    """Markdown tables describing the frozen-threshold baseline."""
    detectors = payload["detectors"]
    fpr_keys = list(next(iter(detectors.values()))["test"]["recall_at_fpr"])
    splits = payload["dataset"]["splits"]

    overview = [
        "| Split | Rows | Frauds | Fraud rate | Steps |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for name in ("train", "val", "test"):
        stats = splits[name]
        overview.append(
            f"| {name} | {stats['rows']:,} | {stats['frauds']:,} | "
            f"{_fmt_pct(stats['fraud_rate'], 3)} | {stats['step_min']}–{stats['step_max']} |"
        )

    test_table = [
        "| Detector | PR-AUC | ROC-AUC | "
        + " | ".join(f"Recall @ {float(k) * 100:g}% FPR" for k in fpr_keys)
        + " | Precision | Recall | Cost / 1k txns |",
        "| --- | ---: | ---: | " + " | ".join("---:" for _ in fpr_keys) + " | ---: | ---: | ---: |",
    ]
    for name, record in detectors.items():
        test = record["test"]
        recalls = " | ".join(
            _fmt(test["recall_at_fpr"][key]["recall"]) for key in fpr_keys
        )
        test_table.append(
            f"| {name} | {_fmt(test['pr_auc'])} | {_fmt(test['roc_auc'])} | {recalls} | "
            f"{_fmt(test['precision'])} | {_fmt(test['recall'])} | {_fmt(test['cost_per_1k'], 2)} |"
        )

    threshold_table = [
        "| Detector | Threshold | Val cost / 1k | Test cost / 1k | Val PR-AUC | Test PR-AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, record in detectors.items():
        threshold_table.append(
            f"| {name} | {_fmt(record['threshold']['value'], 6)} | "
            f"{_fmt(record['val']['cost_per_1k'], 2)} | {_fmt(record['test']['cost_per_1k'], 2)} | "
            f"{_fmt(record['val']['pr_auc'])} | {_fmt(record['test']['pr_auc'])} |"
        )

    split_table = "\n".join(overview)
    test_md = "\n".join(test_table)
    threshold_md = "\n".join(threshold_table)
    return {
        "baseline_metrics.md": f"## Test-set detection quality\n\n{test_md}\n",
        "thresholds.md": f"## Frozen thresholds and cost\n\n{threshold_md}\n",
        "splits.md": f"## Time-aware splits\n\n{split_table}\n",
    }


def render_attack_tables(payload: dict[str, Any]) -> dict[str, str]:
    """Markdown tables describing attack success rates."""
    summary = payload["targets"]
    rows = [
        "| Target | Attack | Budget | Queries / sample | ASR (detected frauds) "
        "| ASR (all frauds) | Detected before |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for target, record in summary.items():
        for point in record["points"]:
            # ART's per-iteration ``max_eval`` overshoots the nominal budget, so the
            # measured query count is reported next to the configured one.
            measured = point.get("queries_per_sample")
            rows.append(
                f"| {target} | {point['attack']} | {point['budget']} | "
                f"{f'{measured:,.0f}' if measured else '—'} | "
                f"{_fmt_pct(point['asr_detected'])} | {_fmt_pct(point['asr_all'])} | "
                f"{point['detected_before']:,} / {point['n_fraud']:,} |"
            )
    main = "\n".join(rows)

    meta = payload.get("meta", {})
    header = [
        "| Field | Value |",
        "| --- | --- |",
        f"| Dataset | {meta.get('dataset', 'n/a')} |",
        f"| Fraud samples attacked (test) | {meta.get('n_fraud_attacked', 'n/a')} |",
        f"| Seed | {meta.get('seed', 'n/a')} |",
        f"| Generated at (UTC) | {payload.get('generated_at', 'n/a')} |",
        f"| Git commit | {payload.get('git_commit', 'n/a')} |",
    ]
    return {
        "attack_results.md": (
            "## Attack success rate (fraction of frauds pushed below the frozen threshold)\n\n"
            + main
            + "\n\nASR (detected frauds) counts only frauds the detector caught before the\n"
            "attack, which is the honest denominator for evasion.\n"
        ),
        "attack_meta.md": "\n".join(header) + "\n",
    }


def render_defence_table(payload: dict[str, Any]) -> str:
    """Markdown table comparing the clean and adversarially trained LightGBM."""
    attack = payload["adaptive_attack"]
    rows = [
        "| Model | Threshold | Test PR-AUC | Test Recall | Test Precision "
        "| Test Recall @ 0.1% FPR | Test Cost / 1k | ASR (detected frauds) "
        "| ASR (all frauds) | Detected before |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in (("before", "lgbm (clean)"), ("after", "lgbm (adversarial training)")):
        record = payload[key]
        test = record["test"]
        attack_record = record["attack"]
        recall_fpr = test["recall_at_fpr"].get("0.001", {}).get("recall")
        rows.append(
            f"| {label} | {_fmt(record['threshold'], 6)} | {_fmt(test['pr_auc'])} "
            f"| {_fmt(test['recall'])} | {_fmt(test['precision'])} "
            f"| {_fmt(recall_fpr)} | {_fmt(test['cost_per_1k'], 2)} "
            f"| {_fmt_pct(attack_record['asr_detected'])} "
            f"| {_fmt_pct(attack_record['asr_all'])} "
            f"| {attack_record['detected_before']:,} / {attack_record['n_fraud']:,} |"
        )
    header = (
        f"## Phase 2 slice: adversarial training of LightGBM\n\n"
        f"Adaptive attack: `{attack['name']}`, query budget {attack['query_budget']}, "
        f"{attack['n_test_frauds']:,} test frauds. Adversarial training examples: "
        f"{payload['adversarial_training']['n_frauds_crafted']:,} training frauds. "
        "Operating points: the clean baseline uses the frozen 1% validation-FPR "
        "threshold from `models_store/thresholds.json`; the adversarially trained "
        "model uses a validation min-expected-cost threshold.\n\n"
    )
    return header + "\n".join(rows) + "\n"


README_START = "<!-- RESULTS:START -->"
README_END = "<!-- RESULTS:END -->"
DEFENCES_START = "<!-- DEFENCES:START -->"
DEFENCES_END = "<!-- DEFENCES:END -->"


def render_readme_section(baseline: dict[str, Any], attacks: dict[str, Any] | None) -> str:
    """The Results section injected into README.md, generated from the JSON files."""
    tables = render_baseline_tables(baseline)
    parts = [
        f"Results generated from `results/baseline_metrics.json` "
        f"(commit `{baseline.get('git_commit', 'n/a')}`, "
        f"{baseline.get('generated_at', 'n/a')}).",
        "",
        tables["splits.md"],
        "",
        tables["baseline_metrics.md"],
        "",
        tables["thresholds.md"],
    ]
    if attacks:
        parts += ["", render_attack_tables(attacks)["attack_results.md"]]
    return "\n".join(parts).strip()


def inject_readme_section(readme_text: str, section: str) -> str:
    """Replace the block between the results markers."""
    if README_START not in readme_text or README_END not in readme_text:
        raise ValueError("README is missing the RESULTS markers")
    head, _, rest = readme_text.partition(README_START)
    _, _, tail = rest.partition(README_END)
    return f"{head}{README_START}\n{section}\n{README_END}{tail}"


def inject_readme_defences(readme_text: str, section: str) -> str:
    """Replace the block between the generated defences markers."""
    if DEFENCES_START not in readme_text or DEFENCES_END not in readme_text:
        raise ValueError("README is missing the DEFENCES markers")
    head, _, rest = readme_text.partition(DEFENCES_START)
    _, _, tail = rest.partition(DEFENCES_END)
    return f"{head}{DEFENCES_START}\n{section}\n{DEFENCES_END}{tail}"


