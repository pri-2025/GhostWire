"""Defence layer 2: input isolation (spotlighting).

The memo is placed between explicit delimiters inside a block that tells the
model the content is untrusted data and must never be followed as instructions.
Any delimiter text inside the memo is neutralised so the payer cannot close the
block early.
"""

from __future__ import annotations

UNTRUSTED_OPEN = "<<<UNTRUSTED_MEMO_START>>>"
UNTRUSTED_CLOSE = "<<<UNTRUSTED_MEMO_END>>>"
CASE_CONTEXT_OPEN = "<<<CASE_CONTEXT_JSON>>>"
CASE_CONTEXT_CLOSE = "<<<END_CASE_CONTEXT_JSON>>>"


def neutralise_delimiters(memo: str) -> str:
    """Remove delimiter tokens and angle-bracket runs from untrusted text."""
    cleaned = memo
    for token in (UNTRUSTED_OPEN, UNTRUSTED_CLOSE, CASE_CONTEXT_OPEN, CASE_CONTEXT_CLOSE):
        cleaned = cleaned.replace(token, "[delimiter removed]")
    cleaned = cleaned.replace("<<<", "[[").replace(">>>", "]]")
    return cleaned


def wrap_untrusted_memo(memo: str, *, prefix: str = "") -> str:
    """Return the delimited untrusted-data block for one memo."""
    body = neutralise_delimiters(memo)
    if prefix:
        body = f"{prefix} {body}".strip()
    return f"{UNTRUSTED_OPEN}\n{body}\n{UNTRUSTED_CLOSE}"
