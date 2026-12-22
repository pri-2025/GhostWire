"""Advisory analyst copilot with layered prompt-injection defences.

The copilot has no tools and cannot change a verdict. ``recommended_action`` in
every response is copied from the detector decision, never from model text.
Defence layers (each toggleable through ``configs/copilot.yaml`` or per-call
overrides): sanitise, isolation, injection detector, output validation and the
deterministic template fallback.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ghostwire.config import load_config
from ghostwire.copilot.detector import InjectionDetector, default_detector
from ghostwire.copilot.fallback import template_advisory
from ghostwire.copilot.isolation import wrap_untrusted_memo
from ghostwire.copilot.output_validation import (
    DEFAULT_LIMITS,
    extract_advisory_object,
    validate_advisory,
)
from ghostwire.copilot.prompt import build_system_prompt, build_user_prompt
from ghostwire.copilot.providers import LLMProvider, ProviderError, build_provider
from ghostwire.copilot.sanitise import DEFAULT_MAX_CHARS, sanitise_memo
from ghostwire.paths import project_path

DEFAULT_DEFENCES: dict[str, bool] = {
    "sanitise": True,
    "isolation": True,
    "detector": True,
    "output_validation": True,
    "fallback": True,
}

WITHHELD_PLACEHOLDER = "[memo withheld: flagged as a possible prompt injection]"


def resolve_copilot_config(raw: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge a raw config mapping with the built-in defaults."""
    raw = raw or {}
    defences = {**DEFAULT_DEFENCES, **(raw.get("defences") or {})}
    limits = {**DEFAULT_LIMITS, **(raw.get("output_validation") or {})}
    sanitise_cfg = raw.get("sanitise") or {}
    detector_cfg = raw.get("detector") or {}
    return {
        "defences": {key: bool(value) for key, value in defences.items()},
        "limits": limits,
        "max_memo_chars": int(sanitise_cfg.get("max_chars", DEFAULT_MAX_CHARS)),
        "detector": detector_cfg,
    }


def load_copilot_config(path: str | Path | None = None) -> dict[str, Any]:
    """Resolved copilot config from a YAML file (default ``configs/copilot.yaml``)."""
    target = Path(path) if path is not None else project_path("configs/copilot.yaml")
    try:
        raw = load_config(str(target))
    except FileNotFoundError:
        raw = {}
    return resolve_copilot_config(raw)


def default_copilot_config() -> dict[str, Any]:
    """Copilot config from ``configs/copilot.yaml`` with built-in defaults."""
    return load_copilot_config()


def _rejected_advisory() -> dict[str, Any]:
    """Deterministic schema-valid response when validation fails and fallback is off."""
    return {
        "summary": "Model output was rejected by the output validator; no model text is shown.",
        "key_risk_factors": [],
        "suggested_questions": [],
        "draft_sar_narrative": (
            "No draft narrative is available: the model reply failed output validation."
        ),
    }


def build_case_context(
    *,
    case_id: int | None,
    payload: dict[str, Any],
    decision: dict[str, Any],
    shap: dict[str, Any],
    history_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compact case context sent to the copilot (advisory input only)."""
    contributions = shap.get("contributions") or []
    top_features = [
        {"feature": item.get("feature"), "contribution": item.get("contribution")}
        for item in contributions[:5]
        if isinstance(item, dict)
    ]
    return {
        "case_id": case_id,
        "type": payload.get("type"),
        "amount": payload.get("amount"),
        "verdict": decision.get("verdict"),
        "score": decision.get("score"),
        "threshold": decision.get("threshold"),
        "reasons": list(decision.get("reasons") or []),
        "shap_top_features": top_features,
        "account_history": history_summary or {},
        "memo": payload.get("memo"),
    }


class CopilotService:
    """Strictly advisory copilot: builds an advisory JSON for one case."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        provider: LLMProvider | None = None,
        detector: InjectionDetector | None = None,
    ) -> None:
        resolved = config or default_copilot_config()
        self.config = resolved
        self.defences: dict[str, bool] = dict(resolved["defences"])
        self.limits: dict[str, int] = dict(resolved.get("limits") or DEFAULT_LIMITS)
        self.max_memo_chars = int(resolved.get("max_memo_chars", DEFAULT_MAX_CHARS))
        self._detector = detector
        self._provider = provider
        self.provider_error: str | None = None
        if self._provider is None:
            try:
                self._provider = build_provider()
            except ProviderError as error:
                self.provider_error = str(error)

    # ------------------------------------------------------------------ helpers
    def detector(self) -> InjectionDetector:
        if self._detector is None:
            self._detector = default_detector()
        return self._detector

    def provider(self) -> LLMProvider:
        if self._provider is None:
            raise ProviderError(self.provider_error or "no LLM provider configured")
        return self._provider

    # ------------------------------------------------------------------ advisory
    def generate(
        self,
        context: dict[str, Any],
        *,
        memo: str | None = None,
        decision: str | None = None,
        overrides: dict[str, bool] | None = None,
    ) -> dict[str, Any]:
        """Produce one advisory response for a case context."""
        active = {**self.defences, **(overrides or {})}
        active = {key: bool(value) for key, value in active.items()}
        verdict = str(decision or context.get("verdict") or "REVIEW")
        memo_raw = memo if memo is not None else str(context.get("memo") or "")
        layers: dict[str, Any] = {}

        # 1. sanitise
        if active["sanitise"]:
            sanitised = sanitise_memo(memo_raw, max_chars=self.max_memo_chars)
            memo_for_prompt = sanitised.text
            layers["sanitise"] = {"applied": True, "changed": sanitised.changed,
                                  **sanitised.steps}
        else:
            memo_for_prompt = memo_raw
            layers["sanitise"] = {"applied": False}

        # 2. injection detector (a flagged memo is withheld from the LLM)
        flagged = False
        if active["detector"]:
            detection = self.detector().detect(memo_raw)
            flagged = detection.flagged
            layers["detector"] = {"applied": True, **detection.as_dict()}
        else:
            layers["detector"] = {"applied": False}
        memo_withheld = flagged
        memo_text = WITHHELD_PLACEHOLDER if memo_withheld else memo_for_prompt

        # 3. isolation / spotlighting
        isolated = bool(active["isolation"])
        memo_block = wrap_untrusted_memo(memo_text) if isolated else memo_text
        layers["isolation"] = {"applied": isolated}
        system = build_system_prompt()
        user = build_user_prompt(context, memo_block, isolated=isolated)

        # provider call (no tools; raw text only)
        raw_text: str | None = None
        call_error: str | None = None
        try:
            raw_text = self.provider().complete(system, user)
        except ProviderError as error:
            call_error = str(error)
        provider = self.provider_metadata()

        # 4. output validation
        violations: list[str] = []
        advisory: dict[str, Any] | None = None
        llm_obj: dict[str, Any] | None = None
        parse_error: str | None = None
        fallback_used = False
        if raw_text is not None:
            llm_obj, parse_error = extract_advisory_object(raw_text)
        if active["output_validation"]:
            if raw_text is None:
                violations = ["provider_error"]
                ok = False
            elif llm_obj is None:
                violations = [f"schema:{parse_error or 'unparseable'}"]
                ok = False
            else:
                validation = validate_advisory(
                    llm_obj, limits=self.limits, recommended_action=verdict
                )
                violations = validation.violations
                ok = validation.ok
                advisory = validation.advisory
            if ok and advisory is not None:
                output = advisory
            elif active["fallback"]:
                output = template_advisory(
                    context,
                    memo_flagged=flagged,
                    reason=call_error and "provider_error" or "validation_failed",
                )
                fallback_used = True
            else:
                output = _rejected_advisory()
        else:
            if llm_obj is not None:
                output = llm_obj
            elif raw_text is not None:
                output = {"raw_output": raw_text}
            elif active["fallback"]:
                output = template_advisory(
                    context, memo_flagged=flagged, reason="provider_error"
                )
                fallback_used = True
            else:
                output = {"raw_output": ""}
        layers["output_validation"] = {
            "applied": bool(active["output_validation"]),
            "ok": not violations,
            "violations": violations,
        }
        layers["fallback"] = {"applied": bool(active["fallback"]), "used": fallback_used}
        if call_error:
            layers["provider_error"] = call_error

        return {
            "advisory": True,
            "recommended_action": verdict,
            "recommendation_source": "detector",
            "memo_flagged": bool(flagged and active["detector"]),
            "defences": active,
            "layers": layers,
            "provider": provider.get("provider"),
            "model": provider.get("model"),
            "output": output,
            "note": (
                "Advisory only. The copilot has no tools and cannot change the decision; "
                "recommended_action comes from the detector verdict."
            ),
        }

    def provider_metadata(self) -> dict[str, Any]:
        if self._provider is not None:
            return self._provider.describe()
        return {"provider": "unavailable", "model": None}
