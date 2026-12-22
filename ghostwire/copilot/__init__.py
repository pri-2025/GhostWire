"""Analyst copilot: advisory summaries with layered prompt-injection defences."""

from ghostwire.copilot.copilot import (
    CopilotService,
    build_case_context,
    default_copilot_config,
)
from ghostwire.copilot.detector import InjectionDetector, default_detector
from ghostwire.copilot.output_validation import validate_advisory
from ghostwire.copilot.providers import LLMConfig, MockProvider, build_provider
from ghostwire.copilot.sanitise import sanitise_memo

__all__ = [
    "CopilotService",
    "InjectionDetector",
    "LLMConfig",
    "MockProvider",
    "build_case_context",
    "build_provider",
    "default_copilot_config",
    "default_detector",
    "sanitise_memo",
    "validate_advisory",
]
