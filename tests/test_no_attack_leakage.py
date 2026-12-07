"""Guard rail: the detection path must not know anything about attacks or labels.

Inputs to the detectors are engineered features only. This test fails the build if
an attack/evaluation identifier leaks into the modules that run in production.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from ghostwire.paths import project_path

DETECTION_MODULES = ("ghostwire/api", "ghostwire/models", "ghostwire/features")

#: Identifiers that only exist in the evaluation harness, never in production code.
FORBIDDEN = (
    r"\bisFraud\b",
    r"\bis_fraud\b",
    r"\bisFlaggedFraud\b",
    r"\bis_flagged_fraud\b",
    r"\battack_id\b",
    r"\battack_flag\b",
    r"\bis_attack\b",
    r"\bis_adversarial\b",
    r"\badv_example\b",
    r"\by_adv\b",
)


def _python_files() -> list[Path]:
    files: list[Path] = []
    for module in DETECTION_MODULES:
        files.extend(sorted(project_path(module).rglob("*.py")))
    assert files, "no detection modules found"
    return files


@pytest.mark.parametrize("pattern", FORBIDDEN)
def test_detection_path_has_no_attack_or_label_identifiers(pattern: str) -> None:
    offenders: list[str] = []
    for path in _python_files():
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(pattern, text):
            line = text.count("\n", 0, match.start()) + 1
            offenders.append(f"{path.relative_to(project_path())}:{line}")
    assert not offenders, f"{pattern} leaked into the detection path: {offenders}"


def test_api_schema_cannot_express_attack_metadata() -> None:
    from ghostwire.api.schema import TransactionRequest

    names = " ".join(TransactionRequest.model_fields).lower()
    for token in ("attack", "adversarial", "fraud", "label", "threshold", "epsilon"):
        assert token not in names, f"request schema exposes {token!r}"


def test_attack_modules_are_separate_from_detection_modules() -> None:
    """Attacks may import detectors; detectors must never import attacks."""
    offenders = []
    for path in _python_files():
        text = path.read_text(encoding="utf-8")
        if re.search(r"ghostwire\.attacks", text) or re.search(r"ghostwire\.eval", text):
            offenders.append(str(path.relative_to(project_path())))
    assert not offenders, f"detection modules import evaluation/attack code: {offenders}"
