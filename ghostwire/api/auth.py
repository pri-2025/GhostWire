"""API-key authentication, role checks and per-key rate limiting."""

from __future__ import annotations

import hashlib
import threading
import time
from collections import deque

from sqlalchemy import select
from sqlalchemy.orm import Session

from ghostwire.api.db import ApiKey

ROLE_LEVELS: dict[str, int] = {"service": 1, "analyst": 2, "admin": 3}


def hash_api_key(raw_key: str) -> str:
    """SHA-256 digest of a raw API key (raw keys are never stored)."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def role_level(role: str) -> int:
    """Numeric privilege level for a role name."""
    return ROLE_LEVELS.get(role, 0)


def key_prefix(raw_key: str) -> str:
    """Short non-secret prefix used to identify a key in responses."""
    return raw_key[:8]


class RateLimiter:
    """Thread-safe sliding-window limiter keyed by API-key id."""

    def __init__(self, window_seconds: float = 60.0) -> None:
        self.window_seconds = float(window_seconds)
        self._hits: dict[int, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key_id: int, limit: int, now: float | None = None) -> tuple[bool, int, int]:
        """Record a hit and return (allowed, remaining, retry_after_seconds)."""
        if limit <= 0:
            return True, 0, 0
        moment = time.monotonic() if now is None else float(now)
        cutoff = moment - self.window_seconds
        with self._lock:
            hits = self._hits.setdefault(key_id, deque())
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= limit:
                retry_after = max(1, int(round(hits[0] + self.window_seconds - moment)))
                return False, 0, retry_after
            hits.append(moment)
            return True, max(limit - len(hits), 0), 0

    def reset(self) -> None:
        """Clear all windows (used by tests)."""
        with self._lock:
            self._hits.clear()


def lookup_api_key(session: Session, raw_key: str) -> ApiKey | None:
    """Find an active API key row for a raw key, or None."""
    digest = hash_api_key(raw_key)
    return session.execute(select(ApiKey).where(ApiKey.key_hash == digest)).scalar_one_or_none()


def seed_api_keys(
    session: Session,
    keys: dict[str, str],
    rate_limits: dict[str, int] | None = None,
) -> None:
    """Insert the configured role keys if they are not present yet (idempotent)."""
    limits = rate_limits or {}
    for role, raw_key in keys.items():
        digest = hash_api_key(raw_key)
        existing = session.execute(
            select(ApiKey).where(ApiKey.key_hash == digest)
        ).scalar_one_or_none()
        if existing is not None:
            continue
        session.add(
            ApiKey(
                key_hash=digest,
                prefix=key_prefix(raw_key),
                role=role,
                rate_limit_per_min=int(limits.get(role, 60)),
                active=True,
            )
        )
    session.flush()
