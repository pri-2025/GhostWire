"""Query-probing monitor for black-box evasion attempts.

Each query is mapped to a source identity (the originating account in this
project, or an API client key in a deployment). For every identity the monitor
keeps a sliding window of recent query vectors in standardised feature space.
When a query is close to at least ``min_near_duplicates`` other queries from the
same identity inside the window, the identity is flagged as probing. The response
is then either blocked or degraded (a constant "flagged" decision, which gives a
decision-based attacker no information).

No label and no attack flag is used here: the monitor only sees the feature
vectors that the scoring API receives.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ghostwire.models.preprocessing import Standardizer


@dataclass
class QueryMonitorConfig:
    """Tunable knobs (see configs/defence.yaml::query_monitor)."""

    window: int = 20
    duplicate_distance: float = 0.5
    min_near_duplicates: int = 5
    action: str = "block"

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> QueryMonitorConfig:
        """Parse the YAML block."""
        action = str(cfg.get("action", "block"))
        if action not in ("block", "degrade"):
            raise ValueError("query_monitor.action must be 'block' or 'degrade'")
        return cls(
            window=int(cfg.get("window", 20)),
            duplicate_distance=float(cfg.get("duplicate_distance", 0.5)),
            min_near_duplicates=int(cfg.get("min_near_duplicates", 5)),
            action=action,
        )


@dataclass
class IdentityState:
    """Sliding window and flag state for one identity."""

    recent: deque[np.ndarray] = field(default_factory=deque)
    flagged: bool = False
    queries: int = 0
    flagged_queries: int = 0


class QueryMonitor:
    """Detect near-duplicate probing bursts per source identity."""

    def __init__(self, config: QueryMonitorConfig, scaler: Standardizer) -> None:
        self.config = config
        self.scaler = scaler
        self.identities: dict[str, IdentityState] = {}
        self._lock = threading.Lock()

    def state(self, identity: str) -> IdentityState:
        """Fetch or create the state for ``identity``."""
        if identity not in self.identities:
            self.identities[identity] = IdentityState(
                recent=deque(maxlen=self.config.window)
            )
        return self.identities[identity]

    def observe_batch(self, identity: str, features: np.ndarray) -> np.ndarray:
        """Register a batch of queries and return a boolean blocked mask.

        A query is flagged when at least ``min_near_duplicates`` vectors in the
        identity's recent window are closer than ``duplicate_distance`` in
        standardised feature space. Once an identity is flagged, every later query
        from that identity is blocked (or degraded, which the oracle treats the
        same way: a constant positive decision).
        """
        scaled = self.scaler.transform(np.atleast_2d(features)).astype(np.float64)
        with self._lock:
            state = self.state(identity)
            blocked = np.zeros(scaled.shape[0], dtype=bool)
            for i, vector in enumerate(scaled):
                state.queries += 1
                if state.flagged:
                    state.flagged_queries += 1
                    blocked[i] = True
                    continue
                matches = 0
                for previous in state.recent:
                    if float(np.linalg.norm(vector - previous)) < self.config.duplicate_distance:
                        matches += 1
                if matches >= self.config.min_near_duplicates:
                    state.flagged = True
                    state.flagged_queries += 1
                    blocked[i] = True
                state.recent.append(vector)
            return blocked

    def summary(self) -> dict[str, Any]:
        """Detector-level counts over all identities seen so far."""
        total_ids = len(self.identities)
        flagged_ids = sum(1 for s in self.identities.values() if s.flagged)
        total_queries = sum(s.queries for s in self.identities.values())
        blocked_queries = sum(s.flagged_queries for s in self.identities.values())
        return {
            "identities": total_ids,
            "flagged_identities": flagged_ids,
            "identity_flag_rate": flagged_ids / total_ids if total_ids else float("nan"),
            "queries": total_queries,
            "blocked_queries": blocked_queries,
            "blocked_query_rate": (
                blocked_queries / total_queries if total_queries else float("nan")
            ),
        }
