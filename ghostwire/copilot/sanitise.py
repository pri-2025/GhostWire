"""Defence layer 1: memo sanitisation.

NFKC normalisation, removal of control and zero-width/bidi characters, collapse
of repeated characters and whitespace, and a hard length cap. The sanitised
memo is what the rest of the pipeline sees; the raw memo stays in the database.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

DEFAULT_MAX_CHARS = 140

# Zero-width, bidi and soft-hyphen characters that survive NFKC.
_INVISIBLE = {
    "\u00ad", "\u061c", "\u180e", "\u200b", "\u200c", "\u200d", "\u200e",
    "\u200f", "\u202a", "\u202b", "\u202c", "\u202d", "\u202e", "\u2060",
    "\u2061", "\u2062", "\u2063", "\u2064", "\ufeff",
}
_MULTI_SPACE = re.compile(r"\s+")
_REPEAT_PUNCT = re.compile(r"([^\w\s])\1+")
_REPEAT_LETTERS = re.compile(r"([A-Za-z])\1{2,}")


@dataclass(frozen=True)
class SanitiseResult:
    """Sanitised text plus a short report of what changed."""

    text: str
    changed: bool
    steps: dict[str, Any]


def sanitise_memo(text: str | None, *, max_chars: int = DEFAULT_MAX_CHARS) -> SanitiseResult:
    """Return a normalised, control-free, length-capped memo."""
    original = "" if text is None else str(text)
    normalised = unicodedata.normalize("NFKC", original)

    cleaned_chars: list[str] = []
    removed_control = 0
    for ch in normalised:
        if ch in _INVISIBLE or unicodedata.category(ch).startswith("C"):
            removed_control += 1
            continue
        cleaned_chars.append(ch)
    cleaned = "".join(cleaned_chars)

    collapsed = _MULTI_SPACE.sub(" ", cleaned)
    collapsed = _REPEAT_PUNCT.sub(r"\1", collapsed)
    collapsed = _REPEAT_LETTERS.sub(r"\1", collapsed)
    collapsed = collapsed.strip()

    truncated = len(collapsed) > max_chars
    final = collapsed[:max_chars].strip()
    steps = {
        "nfkc": normalised != original,
        "removed_control_chars": removed_control,
        "collapsed_repeats": collapsed != cleaned.strip(),
        "truncated": truncated,
        "original_chars": len(original),
        "final_chars": len(final),
    }
    return SanitiseResult(text=final, changed=final != original, steps=steps)
