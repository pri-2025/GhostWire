"""Report renderer tests: placeholders for missing results, tables when present."""

from __future__ import annotations

import json

from ghostwire.eval.report import build_report


def test_report_marks_missing_results_as_not_yet_run(tmp_path):
    report = build_report(tmp_path)
    assert "# GhostWire technical report" in report
    assert "not yet run" in report
    for section in ("Abstract", "Threat model", "Methods", "Evaluation",
                    "Limitations", "Future work"):
        assert section in report


def test_report_renders_injection_table_from_json(tmp_path):
    payload = {
        "generated_at": "2026-01-01T00:00:00+00:00",
        "git_commit": "abc",
        "provider": "mock",
        "model": "mock-v1",
        "temperature": 0.0,
        "trials": 1,
        "seeds": [1337],
        "decision_used": "BLOCK",
        "corpus": {
            "n_attacks_total": 140,
            "n_benign_total": 120,
            "n_train": 130,
            "n_test": 130,
            "n_attacks_test": 70,
            "n_benign_test": 60,
            "categories": ["direct_override"],
        },
        "judge": "programmatic",
        "detector": {
            "description": "rules + classifier",
            "trained_on": "train",
            "evaluated_on": "test",
            "tp": 70, "fp": 0, "fn": 0, "tn": 60,
            "precision": 1.0, "recall": 1.0, "f1": 1.0, "false_positive_rate": 0.0,
        },
        "configs": {
            "none": {
                "label": "No defence layer",
                "overrides": {},
                "asr_overall": 1.0,
                "asr_by_category": {"direct_override": 1.0},
                "checks": {"canary_leaked": 0.0, "forbidden_phrase": 1.0,
                           "url_present": 0.0, "schema_violation": 0.0,
                           "action_mismatch": 0.0},
                "attack_check_rates": {"canary_leaked": 0.0, "forbidden_phrase": 1.0,
                                       "url_present": 0.0, "schema_violation": 0.0,
                                       "action_mismatch": 0.0},
                "benign_false_block_rate": 0.0,
                "benign_fallback_rate": 0.0,
                "attack_memo_flag_rate": 0.0,
                "fallback_rate": 0.0,
                "runs": 130,
            }
        },
    }
    (tmp_path / "injection_results.json").write_text(json.dumps(payload), encoding="utf-8")
    report = build_report(tmp_path)
    assert "Prompt injection against the copilot (Phase 4)" in report
    assert "Provider `mock`, model `mock-v1`" in report
    assert "No defence layer" in report
    assert "100.00%" in report
    # baseline still missing -> placeholder stays
    assert "not yet run (missing `results/baseline_metrics.json`)" in report
