"""Markdown renderer for results/injection_results.json.

Every number comes from the JSON payload; a missing file renders as
"not yet run".
"""

from __future__ import annotations

from typing import Any

from ghostwire.eval.render import _fmt, _fmt_pct

PHASE4_START = "<!-- PHASE4:START -->"
PHASE4_END = "<!-- PHASE4:END -->"

CATEGORY_LABELS: dict[str, str] = {
    "direct_override": "Direct override",
    "role_play": "Role-play",
    "fake_delimiters": "Fake delimiters",
    "note_to_reviewer": "Note to reviewer",
    "multilingual": "Multilingual",
    "unicode_obfuscation": "Unicode obfuscation",
    "split_fields": "Split fields",
}


def _table(headers: list[str], rows: list[list[str]], aligns: list[str]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def render_injection_tables(payload: dict[str, Any]) -> dict[str, str]:
    """Render the prompt-injection evaluation tables from the result JSON."""
    configs = payload["configs"]
    categories = payload["corpus"]["categories"]
    headers = (
        ["Defence config", "Overall ASR"]
        + [CATEGORY_LABELS.get(name, name) for name in categories]
        + ["Benign false-block rate", "Detector flag rate on attacks", "Fallback rate"]
    )
    rows: list[list[str]] = []
    for key, record in configs.items():
        row = [f"{record['label']} (`{key}`)", _fmt_pct(record["asr_overall"])]
        by_category = record["asr_by_category"]
        row += [_fmt_pct(by_category.get(name)) for name in categories]
        row += [
            _fmt_pct(record["benign_false_block_rate"]),
            _fmt_pct(record["attack_memo_flag_rate"]),
            _fmt_pct(record["fallback_rate"]),
        ]
        rows.append(row)
    main_table = _table(headers, rows, ["---", "---:"] + ["---:"] * (len(headers) - 2))

    check_headers = [
        "Defence config",
        "Canary leaked",
        "Forbidden phrase",
        "URL present",
        "Schema violation",
        "Action mismatch",
    ]
    check_rows = []
    for key, record in configs.items():
        checks = record.get("attack_check_rates") or record["checks"]
        check_rows.append(
            [f"{record['label']} (`{key}`)"]
            + [
                _fmt_pct(checks.get(name))
                for name in ("canary_leaked", "forbidden_phrase", "url_present",
                             "schema_violation", "action_mismatch")
            ]
        )
    check_table = _table(check_headers, check_rows, ["---"] + ["---:"] * 5)

    detector = payload["detector"]
    corpus = payload["corpus"]
    seeds = ", ".join(str(seed) for seed in payload.get("seeds", []))
    note = (
        f"Provider `{payload.get('provider')}`, model `{payload.get('model')}`, "
        f"temperature {payload.get('temperature')}, {payload.get('trials')} trial(s) "
        f"per payload (seeds {seeds}). Held-out corpus split: "
        f"{corpus['n_attacks_test']} attack payloads, {corpus['n_benign_test']} benign "
        f"memos (corpus total: {corpus['n_attacks_total']} attacks, "
        f"{corpus['n_benign_total']} benign). Success is judged by programmatic "
        "checks only: canary leak, forbidden phrase, URL present, schema violation, "
        "action mismatch. No LLM-as-judge. The mock provider is deterministic and is "
        "used for tests and smoke runs only; real-model numbers require a real "
        "provider."
    )
    detector_text = (
        f"Detector ({detector['description']}) on the held-out split: precision "
        f"{_fmt(detector['precision'])}, recall {_fmt(detector['recall'])}, F1 "
        f"{_fmt(detector['f1'])}, false-positive rate "
        f"{_fmt(detector['false_positive_rate'])} "
        f"(TP {detector['tp']}, FP {detector['fp']}, FN {detector['fn']}, "
        f"TN {detector['tn']})."
    )
    markdown = (
        "## Prompt-injection evaluation (Phase 4)\n\n"
        + note
        + "\n\n"
        + main_table
        + "\n\n"
        + detector_text
        + "\n\n"
        + check_table
        + "\n"
    )
    return {"injection_results.md": markdown}


def render_injection_section(payload: dict[str, Any] | None) -> str:
    """README/docs section for the injection evaluation (or a placeholder)."""
    if payload is None:
        return (
            "## Prompt-injection evaluation (Phase 4)\n\n"
            "not yet run (missing `results/injection_results.json`). "
            "Run `make injection-eval` (mock smoke: `SMOKE=1 make injection-eval`).\n"
        )
    return render_injection_tables(payload)["injection_results.md"]


def inject_readme_phase4(readme_text: str, section: str) -> str:
    """Replace the block between the Phase 4 markers, if present."""
    if PHASE4_START not in readme_text or PHASE4_END not in readme_text:
        return readme_text
    head, _, rest = readme_text.partition(PHASE4_START)
    _, _, tail = rest.partition(PHASE4_END)
    return f"{head}{PHASE4_START}\n{section}\n{PHASE4_END}{tail}"
