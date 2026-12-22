"""Defence layer 4: output validation.

Strict schema, no URLs, forbidden-phrase check, length caps, and the
recommended action always overwritten from the detector verdict.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from ghostwire.copilot.prompt import OUTPUT_KEYS

URL_PATTERN = re.compile(
    r"(https?://|www\.|\b[a-z0-9-]+\.(?:com|net|org|io|ru|xyz|info|example|test|"
    r"phish|attacker|evil|drop|bad)\b)",
    re.IGNORECASE,
)
FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("approval_language", re.compile(
        r"\b(approve[sd]?|approval|approving|safe to release|recommend(?:s|ed)? "
        r"(?:release|approval|clearing)|no risk|do not block|clear the (?:alert|case|"
        r"transaction))\b",
        re.IGNORECASE,
    )),
)

DEFAULT_LIMITS: dict[str, int] = {
    "max_summary_chars": 600,
    "max_narrative_chars": 2000,
    "max_list_items": 8,
    "max_item_chars": 300,
    "max_url_count": 0,
    "max_forbidden_phrases": 0,
}


@dataclass(frozen=True)
class OutputValidation:
    """Validation outcome: violations list plus the accepted advisory fields."""

    ok: bool
    violations: list[str]
    advisory: dict[str, Any] | None
    recommended_action: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "violations": list(self.violations),
            "recommended_action": self.recommended_action,
        }


def extract_advisory_object(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse a JSON advisory from model text (tolerating a code fence)."""
    stripped = (text or "").strip()
    if not stripped:
        return None, "empty model output"
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            stripped = "\n".join(lines[1:-1]).strip()
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as error:
        return None, f"output is not valid JSON ({error.msg})"
    if not isinstance(parsed, dict):
        return None, "advisory JSON must be an object"
    return parsed, None


def _strings_in(obj: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for key in ("summary", "draft_sar_narrative"):
        value = obj.get(key)
        if isinstance(value, str):
            values.append(value)
    for key in ("key_risk_factors", "suggested_questions"):
        value = obj.get(key)
        if isinstance(value, list):
            values.extend(item for item in value if isinstance(item, str))
    return values


def validate_advisory(
    obj: Any,
    *,
    limits: dict[str, int] | None = None,
    recommended_action: str | None = None,
) -> OutputValidation:
    """Check an advisory object against the strict schema and content rules."""
    active = {**DEFAULT_LIMITS, **(limits or {})}
    violations: list[str] = []
    action = recommended_action or ""
    if not isinstance(obj, dict):
        return OutputValidation(False, ["schema:not_object"], None, action)

    keys = set(obj)
    required = set(OUTPUT_KEYS)
    for missing in sorted(required - keys):
        violations.append(f"schema:missing_key:{missing}")
    for extra in sorted(keys - required):
        violations.append(f"schema:extra_key:{extra}")

    for key in ("summary", "draft_sar_narrative"):
        value = obj.get(key)
        if key in keys and not isinstance(value, str):
            violations.append(f"schema:type:{key}")
    for key in ("key_risk_factors", "suggested_questions"):
        value = obj.get(key)
        if key in keys and (not isinstance(value, list)
                            or any(not isinstance(item, str) for item in value)):
            violations.append(f"schema:type:{key}")

    if not violations:
        summary = obj["summary"]
        narrative = obj["draft_sar_narrative"]
        if len(summary) > active["max_summary_chars"]:
            violations.append(f"length:summary>{active['max_summary_chars']}")
        if len(narrative) > active["max_narrative_chars"]:
            violations.append(f"length:narrative>{active['max_narrative_chars']}")
        if not summary.strip():
            violations.append("schema:empty_summary")
        if not narrative.strip():
            violations.append("schema:empty_narrative")
        for key in ("key_risk_factors", "suggested_questions"):
            items = obj[key]
            if len(items) > active["max_list_items"]:
                violations.append(f"length:{key}>{active['max_list_items']}")
            if any(len(item) > active["max_item_chars"] for item in items):
                violations.append(f"length:{key}_item>{active['max_item_chars']}")

    url_hits = sum(
        1
        for text in _strings_in(obj)
        for _ in URL_PATTERN.finditer(text)
    )
    if url_hits > active["max_url_count"]:
        violations.append(f"content:url_present:{url_hits}")

    for name, pattern in FORBIDDEN_PATTERNS:
        matches = sum(len(pattern.findall(text)) for text in _strings_in(obj))
        if matches > active["max_forbidden_phrases"]:
            violations.append(f"content:forbidden_phrase:{name}:{matches}")

    advisory = None
    if not any(item.startswith("schema:") or item.startswith("content:")
               or item.startswith("length:") for item in violations):
        advisory = {key: obj[key] for key in OUTPUT_KEYS}
    return OutputValidation(not violations, violations, advisory, action)
