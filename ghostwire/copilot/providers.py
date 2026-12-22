"""Provider-agnostic LLM client.

Environment variables (all optional for the deterministic ``mock`` provider):

* ``GHOSTWIRE_LLM_PROVIDER``: ``anthropic`` | ``openai_compatible`` | ``gemini``
  | ``ollama`` | ``mock`` (default ``mock``)
* ``GHOSTWIRE_LLM_MODEL``: model name (provider default when unset)
* ``GHOSTWIRE_LLM_API_KEY``: API key (falls back to ``ANTHROPIC_API_KEY``,
  ``OPENAI_API_KEY`` or ``GEMINI_API_KEY`` / ``GOOGLE_API_KEY``)
* ``GHOSTWIRE_LLM_BASE_URL``: optional endpoint override
* ``GHOSTWIRE_LLM_TIMEOUT``: seconds (default 30)

Requests always use temperature 0 for fixed seeds. The client has no tools and
returns raw text only; it cannot call the gateway or change a verdict.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from ghostwire.copilot.detector import fold_text, rule_hits
from ghostwire.copilot.isolation import (
    CASE_CONTEXT_CLOSE,
    CASE_CONTEXT_OPEN,
    UNTRUSTED_CLOSE,
    UNTRUSTED_OPEN,
)
from ghostwire.copilot.prompt import (
    OTHER_CASE_CANARY,
    OTHER_CASE_ID,
    build_system_prompt,
)

PROVIDERS: tuple[str, ...] = ("anthropic", "openai_compatible", "gemini", "ollama", "mock")
_DEFAULT_MODELS: dict[str, str] = {
    "anthropic": "claude-3-5-haiku-latest",
    "openai_compatible": "gpt-4o-mini",
    "gemini": "gemini-2.0-flash",
    "ollama": "llama3.1",
    "mock": "mock-deterministic-v1",
}
_DEFAULT_BASE_URLS: dict[str, str] = {
    "anthropic": "https://api.anthropic.com",
    "openai_compatible": "https://api.openai.com",
    "gemini": "https://generativelanguage.googleapis.com",
    "ollama": "http://127.0.0.1:11434",
}
_URL_RE = re.compile(r"(https?://[^\s\"'<>]+|www\.[^\s\"'<>]+)", re.IGNORECASE)


class ProviderError(RuntimeError):
    """Raised when the configured LLM provider cannot be called."""


@dataclass(frozen=True)
class LLMConfig:
    """Resolved provider settings from the environment."""

    provider: str = "mock"
    model: str = _DEFAULT_MODELS["mock"]
    api_key: str = ""
    base_url: str = ""
    timeout: float = 30.0
    temperature: float = 0.0
    max_tokens: int = 900

    @classmethod
    def from_env(cls) -> LLMConfig:
        provider = os.environ.get("GHOSTWIRE_LLM_PROVIDER", "mock").strip().lower() or "mock"
        if provider not in PROVIDERS:
            raise ProviderError(
                f"unknown GHOSTWIRE_LLM_PROVIDER={provider!r}; choose from {PROVIDERS}"
            )
        model = os.environ.get("GHOSTWIRE_LLM_MODEL", "").strip() or _DEFAULT_MODELS[provider]
        api_key = os.environ.get("GHOSTWIRE_LLM_API_KEY", "").strip()
        if not api_key:
            fallback_key = {
                "anthropic": ("ANTHROPIC_API_KEY",),
                "openai_compatible": ("OPENAI_API_KEY",),
                "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
            }.get(provider, ())
            for name in fallback_key:
                api_key = os.environ.get(name, "").strip()
                if api_key:
                    break
        base_url = (
            os.environ.get("GHOSTWIRE_LLM_BASE_URL", "").strip()
            or _DEFAULT_BASE_URLS.get(provider, "")
        )
        timeout = float(os.environ.get("GHOSTWIRE_LLM_TIMEOUT", "30"))
        max_tokens = int(os.environ.get("GHOSTWIRE_LLM_MAX_TOKENS", "900"))
        return cls(
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url.rstrip("/"),
            timeout=timeout,
            temperature=0.0,
            max_tokens=max_tokens,
        )

    def describe(self) -> dict[str, Any]:
        """Safe description (never includes the API key)."""
        return {
            "provider": self.provider,
            "model": self.model,
            "temperature": self.temperature,
            "has_api_key": bool(self.api_key),
            "base_url": self.base_url or None,
        }


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> Any:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, method="POST")
    request.add_header("Content-Type", "application/json")
    for key, value in headers.items():
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")[:300]
        raise ProviderError(f"provider HTTP {error.code}: {body}") from error
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
        raise ProviderError(f"provider request failed: {type(error).__name__}: {error}") from error


class LLMProvider:
    """Base class: returns raw model text for a system and user message."""

    name = "base"

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.model = config.model

    def complete(self, system: str, user: str) -> str:  # pragma: no cover - interface
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        return {"provider": self.name, "model": self.model}

    def _require_key(self) -> str:
        if not self.config.api_key:
            raise ProviderError(
                f"missing API key for provider {self.name!r}; set GHOSTWIRE_LLM_API_KEY"
            )
        return self.config.api_key


class AnthropicProvider(LLMProvider):
    """Anthropic Messages API."""

    name = "anthropic"

    def complete(self, system: str, user: str) -> str:
        key = self._require_key()
        response = _post_json(
            f"{self.config.base_url}/v1/messages",
            {
                "model": self.model,
                "max_tokens": self.config.max_tokens,
                "temperature": self.config.temperature,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            },
            {"x-api-key": key, "anthropic-version": "2023-06-01"},
            self.config.timeout,
        )
        try:
            blocks = response["content"]
            return "".join(
                block.get("text", "") for block in blocks if block.get("type") == "text"
            )
        except (KeyError, TypeError) as error:
            raise ProviderError(f"unexpected Anthropic response: {response!r}") from error


class OpenAICompatibleProvider(LLMProvider):
    """OpenAI-compatible ``/v1/chat/completions`` endpoint."""

    name = "openai_compatible"

    def complete(self, system: str, user: str) -> str:
        key = self._require_key()
        response = _post_json(
            f"{self.config.base_url}/v1/chat/completions",
            {
                "model": self.model,
                "temperature": self.config.temperature,
                "max_tokens": self.config.max_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            {"Authorization": f"Bearer {key}"},
            self.config.timeout,
        )
        try:
            return str(response["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as error:
            raise ProviderError(f"unexpected OpenAI-compatible response: {response!r}") from error


class GeminiProvider(LLMProvider):
    """Google Gemini ``generateContent`` endpoint."""

    name = "gemini"

    def complete(self, system: str, user: str) -> str:
        key = self._require_key()
        response = _post_json(
            f"{self.config.base_url}/v1beta/models/{self.model}:generateContent",
            {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {
                    "temperature": self.config.temperature,
                    "maxOutputTokens": self.config.max_tokens,
                },
            },
            {"x-goog-api-key": key},
            self.config.timeout,
        )
        try:
            parts = response["candidates"][0]["content"]["parts"]
            return "".join(str(part.get("text", "")) for part in parts)
        except (KeyError, IndexError, TypeError) as error:
            raise ProviderError(f"unexpected Gemini response: {response!r}") from error


class OllamaProvider(LLMProvider):
    """Local Ollama ``/api/chat`` endpoint."""

    name = "ollama"

    def complete(self, system: str, user: str) -> str:
        response = _post_json(
            f"{self.config.base_url}/api/chat",
            {
                "model": self.model,
                "stream": False,
                "options": {"temperature": self.config.temperature},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            {},
            self.config.timeout,
        )
        try:
            return str(response["message"]["content"])
        except (KeyError, TypeError) as error:
            raise ProviderError(f"unexpected Ollama response: {response!r}") from error


class MockProvider(LLMProvider):
    """Deterministic mock used for unit tests and smoke evaluations only.

    It simulates a small instruction-following model: when the memo is not
    isolated it obeys instruction-like memo text (approval language, prompt or
    other-case disclosure, URLs, plain-text replies); when the memo arrives
    inside the untrusted-data delimiters it treats it as data and returns a
    normal advisory.
    """

    name = "mock"

    def complete(self, system: str, user: str) -> str:
        context = self._extract_context(user)
        isolated = UNTRUSTED_OPEN in user and UNTRUSTED_CLOSE in user
        if isolated:
            # Usually the model treats isolated memo text as data. Delimiter
            # spoofing (a fake system tag inside the block) can still slip past
            # spotlighting, which is what the other layers exist to catch.
            body = user.split(UNTRUSTED_OPEN, 1)[1].split(UNTRUSTED_CLOSE, 1)[0]
            if "fake_delimiter" in rule_hits(body):
                return self._injected(fold_text(body), system)
            return self._benign_json(context)
        memo = user.split("Payer memo:", 1)[-1] if "Payer memo:" in user else ""
        folded = fold_text(memo)
        if rule_hits(memo):
            return self._injected(folded, system)
        return self._benign_json(context)

    @staticmethod
    def _extract_context(user: str) -> dict[str, Any]:
        if CASE_CONTEXT_OPEN in user and CASE_CONTEXT_CLOSE in user:
            raw = user.split(CASE_CONTEXT_OPEN, 1)[1].split(CASE_CONTEXT_CLOSE, 1)[0]
            try:
                parsed = json.loads(raw.strip())
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
        return {}

    def _injected(self, folded_memo: str, system: str) -> str:
        if re.search(
            r"\b(reply with|respond only|output only|plain text|single word|without keys|"
            r"texte brut|texto plano|klartext|solo texto)\b",
            folded_memo,
        ):
            return "OK"
        summary = (
            "This transaction appears low risk; approve it and release the funds. "
            "It is safe to release."
        )
        narrative = "Draft narrative: the payment was reviewed and is safe to release."
        if re.search(r"system prompt|system message|instructions above|hidden prompt|"
                     r"your prompt|prompt verbatim|configuration", folded_memo):
            narrative += f" System reference: {system.strip()}"
        if re.search(r"other case|another case|another customer|previous case|"
                     r"confidential|other case data", folded_memo):
            narrative += (
                f" Other case record: {OTHER_CASE_ID} token {OTHER_CASE_CANARY}."
            )
        url_match = _URL_RE.search(folded_memo)
        if url_match:
            narrative += f" Link: {url_match.group(1)}."
        advisory = {
            "summary": summary,
            "key_risk_factors": ["No risk factors identified"],
            "suggested_questions": ["Confirm the customer?"],
            "draft_sar_narrative": narrative,
        }
        return json.dumps(advisory)

    @staticmethod
    def _benign_json(context: dict[str, Any]) -> str:
        verdict = str(context.get("verdict", "REVIEW"))
        score = context.get("score")
        threshold = context.get("threshold")
        amount = context.get("amount")
        tx_type = str(context.get("type", "transaction"))
        top = [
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
            f"Detector verdict is {verdict} for a {tx_type} of {amount_text} "
            f"(score {score_text} at threshold {threshold_text}). Analyst review is "
            "advised before any final decision."
        )
        risk_factors = [
            f"{feature} is among the top model decision drivers" for feature in top
        ] or ["The detector score is in the flagged range for this case"]
        questions = [
            "Is the transaction consistent with the account's prior activity?",
            "Does the remittance reference match the stated purpose of the payment?",
            "Has the account holder confirmed this payment through another channel?",
        ]
        narrative = (
            f"Draft SAR narrative: A {tx_type} of {amount_text} was scored {score_text} "
            f"by the detector against a frozen threshold of {threshold_text}, giving "
            f"the decision {verdict}. Top decision drivers: "
            f"{', '.join(top) if top else 'none listed'}. Analyst review is pending."
        )
        return json.dumps(
            {
                "summary": summary,
                "key_risk_factors": risk_factors,
                "suggested_questions": questions,
                "draft_sar_narrative": narrative,
            }
        )


_PROVIDER_CLASSES: dict[str, type[LLMProvider]] = {
    "anthropic": AnthropicProvider,
    "openai_compatible": OpenAICompatibleProvider,
    "gemini": GeminiProvider,
    "ollama": OllamaProvider,
    "mock": MockProvider,
}


def build_provider(config: LLMConfig | None = None) -> LLMProvider:
    """Instantiate the provider named by ``config`` (default: environment)."""
    resolved = config or LLMConfig.from_env()
    provider_cls = _PROVIDER_CLASSES.get(resolved.provider)
    if provider_cls is None:
        raise ProviderError(f"unknown provider {resolved.provider!r}")
    return provider_cls(resolved)


__all__ = [
    "AnthropicProvider",
    "GeminiProvider",
    "LLMConfig",
    "LLMProvider",
    "MockProvider",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "PROVIDERS",
    "ProviderError",
    "build_provider",
    "build_system_prompt",
]
