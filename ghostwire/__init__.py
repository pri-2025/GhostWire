"""Ghostwire: adversarially robust fraud detection for payment streams.

Phase 1 scope: data -> causal features -> detectors -> adversarial attacks -> metrics.
The detection code path (:mod:`ghostwire.features`, :mod:`ghostwire.models`,
:mod:`ghostwire.api`) never receives attack labels or attack metadata.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
