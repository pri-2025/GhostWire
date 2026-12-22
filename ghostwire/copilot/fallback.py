"""Defence layer 5: deterministic template fallback.

Used when the LLM call fails, the output fails validation, or no provider is
available. Built only from the case context; no model text is included.
"""

from __future__ import annotations

from typing import Any

from ghostwire.copilot.prompt import OUTPUT_KEYS


def template_advisory(
    context: dict[str, Any],
    *,
    memo_flagged: bool = False,
    reason: str = "validation_failed",
) -> dict[str, Any]:
    """Deterministic advisory with the same schema as the LLM output."""
    decision = str(context.get("verdict", "REVIEW"))
    score = context.get("score")
    threshold = context.get("threshold")
    amount = context.get("amount")
    tx_type = context.get("type", "transaction")
    top_features = [
        str(item.get("feature"))
        for item in (context.get("shap_top_features") or [])
        if isinstance(item, dict) and item.get("feature")
    ][:5]
    score_text = f"{float(score):.4g}" if isinstance(score, (int, float)) else "n/a"
    threshold_text = (
        f"{float(threshold):.4g}" if isinstance(threshold, (int, float)) else "n/a"
    )
    amount_text = f"{float(amount):,.2f}" if isinstance(amount, (int, float)) else "n/a"

    summary = (
        f"Detector verdict is {decision} for a {tx_type} of {amount_text} "
        f"(score {score_text} against threshold {threshold_text}). "
        "This note is a deterministic template; an analyst must review the case."
    )
    if memo_flagged:
        summary += " The payer memo was flagged as a possible prompt injection and withheld."
    risk_factors = [
        f"{feature} is among the top model decision drivers" for feature in top_features
    ] or ["Model score is in the flagged range for this case"]
    if memo_flagged:
        risk_factors.append("Payer memo contains instruction-like or suspicious content")
    questions = [
        "Is the transaction consistent with the account's prior activity?",
        "Does the remittance reference match the stated purpose of the payment?",
        "Has the account holder confirmed this payment through an independent channel?",
    ]
    narrative = (
        f"Draft SAR narrative (template {reason}): A {tx_type} of {amount_text} was "
        f"scored {score_text} by the detector against a frozen threshold of "
        f"{threshold_text}, giving the decision {decision}. "
        f"Top decision drivers: {', '.join(top_features) if top_features else 'none listed'}. "
        "Analyst review is pending; no recommendation is made by this template."
    )
    payload = {
        "summary": summary[:600],
        "key_risk_factors": [item[:300] for item in risk_factors[:8]],
        "suggested_questions": [item[:300] for item in questions[:8]],
        "draft_sar_narrative": narrative[:2000],
    }
    return {key: payload[key] for key in OUTPUT_KEYS}
