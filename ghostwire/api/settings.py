"""Environment-driven settings for the Phase 3 secure gateway."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from ghostwire.paths import project_path

#: Demo API keys used when the environment does not override them.
DEFAULT_KEYS: dict[str, str] = {
    "service": "gw_service_demo_key",
    "analyst": "gw_analyst_demo_key",
    "admin": "gw_admin_demo_key",
}

#: Default requests-per-minute limits per role.
DEFAULT_RATE_LIMITS: dict[str, int] = {
    "service": 600,
    "analyst": 600,
    "admin": 1200,
}


@dataclass
class GatewaySettings:
    """All gateway configuration; every field can be overridden by the environment."""

    database_url: str = "sqlite:///./ghostwire_gateway.db"
    ui_origin: str = "http://localhost:5173,http://127.0.0.1:5173"
    ledger_key_path: str = "models_store/ledger_signing_key.pem"
    api_keys: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_KEYS))
    rate_limits: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_RATE_LIMITS))
    review_ratio: float = 0.5
    results_dir: str = "results"
    attack_samples_path: str = "data/processed/attack_lab_samples.json"
    threat_config: str = "configs/threat_model.yaml"
    data_config: str = "configs/data.yaml"
    defence_config: str = "configs/defence.yaml"
    copilot_config: str = "configs/copilot.yaml"

    @classmethod
    def from_env(cls) -> GatewaySettings:
        """Build settings from environment variables with safe demo defaults."""
        settings = cls()
        settings.database_url = os.environ.get(
            "GHOSTWIRE_DATABASE_URL", settings.database_url
        )
        settings.ui_origin = os.environ.get("GHOSTWIRE_UI_ORIGIN", settings.ui_origin)
        settings.ledger_key_path = os.environ.get(
            "GHOSTWIRE_LEDGER_KEY_PATH", settings.ledger_key_path
        )
        settings.review_ratio = float(
            os.environ.get("GHOSTWIRE_REVIEW_RATIO", settings.review_ratio)
        )
        settings.results_dir = os.environ.get("GHOSTWIRE_RESULTS_DIR", settings.results_dir)
        settings.attack_samples_path = os.environ.get(
            "GHOSTWIRE_ATTACK_SAMPLES", settings.attack_samples_path
        )
        settings.copilot_config = os.environ.get(
            "GHOSTWIRE_COPILOT_CONFIG", settings.copilot_config
        )
        settings.api_keys = {
            "service": os.environ.get("GHOSTWIRE_SERVICE_KEY", DEFAULT_KEYS["service"]),
            "analyst": os.environ.get("GHOSTWIRE_ANALYST_KEY", DEFAULT_KEYS["analyst"]),
            "admin": os.environ.get("GHOSTWIRE_ADMIN_KEY", DEFAULT_KEYS["admin"]),
        }
        settings.rate_limits = {
            "service": int(
                os.environ.get("GHOSTWIRE_SERVICE_RATE_LIMIT", DEFAULT_RATE_LIMITS["service"])
            ),
            "analyst": int(
                os.environ.get("GHOSTWIRE_ANALYST_RATE_LIMIT", DEFAULT_RATE_LIMITS["analyst"])
            ),
            "admin": int(
                os.environ.get("GHOSTWIRE_ADMIN_RATE_LIMIT", DEFAULT_RATE_LIMITS["admin"])
            ),
        }
        return settings

    def resolve(self, value: str | Path) -> Path:
        """Resolve a possibly-relative project path."""
        path = Path(value)
        return path if path.is_absolute() else project_path(path)
