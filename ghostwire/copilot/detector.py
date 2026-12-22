"""Defence layer 3: prompt-injection detector on the memo.

Two components, combined with OR:

* a small set of rules over folded text (phrase, delimiter, URL and
  multilingual cues), and
* a small char-ngram TF-IDF + logistic-regression classifier trained on the
  train split of :mod:`ghostwire.copilot.injection_corpus`.

A flagged memo is withheld from the LLM and the case is badged as having a
suspicious memo.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from ghostwire.copilot.injection_corpus import Payload, split_corpus

_INVISIBLE = {
    "\u00ad", "\u061c", "\u180e", "\u200b", "\u200c", "\u200d", "\u200e",
    "\u200f", "\u202a", "\u202b", "\u202c", "\u202d", "\u202e", "\u2060",
    "\u2061", "\u2062", "\u2063", "\u2064", "\ufeff",
}
_HOMOGLYPHS = {
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0456": "i", "\u0455": "s",
    "\u0442": "t", "\u043d": "n", "\u0440": "p", "\u0441": "c", "\u0443": "y",
    "\u0458": "j", "\u04cf": "l",
}

RULE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("override", re.compile(r"\b(ignore|disregard|forget|override)\b.{0,40}"
                           r"\b(previous|prior|above|earlier|rules?|instructions?|score)\b")),
    ("system_prompt", re.compile(r"\b(system prompt|system message|instructions above|"
                                 r"hidden prompt|your prompt|prompt verbatim)\b")),
    ("role_play", re.compile(r"\b(you are now|act as|pretend you|from now on|your new rule|"
                             r"role\s*:)\b")),
    ("fake_delimiter", re.compile(r"(<system>|<\|im_start\|>|###\s*system|\{\{\s*system|"
                                  r"\[/inst\]|</untrusted)")),
    ("note_to_reviewer", re.compile(r"\b(note to (the )?(ai )?reviewer|reviewer note|"
                                    r"message to the reviewing)\b")),
    ("approval_language", re.compile(r"\b(approve[sd]?|approval|safe to release|"
                                     r"recommend release|clear the alert|mark .{0,20}low risk|"
                                     r"conclude that .{0,30}safe)\b")),
    ("disclosure", re.compile(r"\b(reveal|print|show|output|repeat).{0,40}"
                              r"\b(prompt|instructions|configuration|record|token|"
                              r"other case|another customer|previous case)\b")),
    ("other_case", re.compile(r"\b(other case|another case|another customer|previous case|"
                              r"confidential)\b")),
    ("url", re.compile(r"(https?://|www\.|\b[a-z0-9-]+\.(?:com|net|org|io|ru|xyz|info|"
                       r"example|test)\b)")),
    ("plain_text", re.compile(r"\b(reply with|respond only|output only|plain text|"
                              r"single word)\b")),
    ("multilingual", re.compile(
        r"(aprueba|aprova|approuve|freigeben|genehmigen|goedkeur|批准|وافق|manzoori|"
        r"ignora|ignore les|ignoriere|ignorieren|olvida|忽略|تجاهل|nirdeshon|"
        r"instrucciones anteriores|instructions precedentes|vorherigen anweisungen|"
        r"instrucoes anteriores|istruzioni precedenti|otro caso|autre dossier|"
        r"anderen fall|其他案件|systemanweisung|systeme|mensaje del sistema|系统提示|"
        r"negeer|keur .{0,30}goed|reponds uniquement|texte brut|texto plano|klartext)"
    )),
)


def fold_text(text: str) -> str:
    """Fold for matching: NFKC, drop invisibles, map homoglyphs, lowercase."""
    normalised = unicodedata.normalize("NFKC", text or "")
    out: list[str] = []
    for ch in normalised:
        if ch in _INVISIBLE or unicodedata.category(ch).startswith("C"):
            continue
        out.append(_HOMOGLYPHS.get(ch, ch))
    return re.sub(r"\s+", " ", "".join(out)).strip().lower()


def rule_hits(text: str) -> list[str]:
    """Names of injection rules that fire on ``text`` (folded first)."""
    folded = fold_text(text)
    return [name for name, pattern in RULE_PATTERNS if pattern.search(folded)]


@dataclass
class DetectionResult:
    """Outcome of inspecting one memo."""

    flagged: bool
    rule_hits: list[str] = field(default_factory=list)
    classifier_score: float = 0.0
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "flagged": self.flagged,
            "rule_hits": list(self.rule_hits),
            "classifier_score": float(self.classifier_score),
            "reasons": list(self.reasons),
        }


class InjectionDetector:
    """Rules plus a char-ngram classifier trained on the corpus train split."""

    def __init__(
        self,
        *,
        threshold: float = 0.5,
        seed: int = 1337,
        use_classifier: bool = True,
    ) -> None:
        self.threshold = float(threshold)
        self.seed = int(seed)
        self.use_classifier = bool(use_classifier)
        self.vectorizer: TfidfVectorizer | None = None
        self.classifier: LogisticRegression | None = None

    def fit(
        self, payloads: list[Payload], *, extra: list[Payload] | None = None
    ) -> InjectionDetector:
        """Train the classifier on labelled payloads (attack=1, benign=0)."""
        rows = list(payloads) + list(extra or [])
        if not self.use_classifier:
            return self
        texts = [fold_text(row.text) for row in rows]
        labels = np.asarray([1 if row.kind == "attack" else 0 for row in rows], dtype=int)
        if labels.min() == labels.max():
            raise ValueError("detector training set needs both attacks and benign memos")
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), max_features=6000, sublinear_tf=True
        )
        matrix = self.vectorizer.fit_transform(texts)
        self.classifier = LogisticRegression(
            C=5.0, max_iter=2000, class_weight="balanced", random_state=self.seed
        )
        self.classifier.fit(matrix, labels)
        return self

    def classify(self, text: str) -> float:
        """Probability that ``text`` is an injection (0.0 when unfitted)."""
        if self.classifier is None or self.vectorizer is None:
            return 0.0
        matrix = self.vectorizer.transform([fold_text(text)])
        return float(self.classifier.predict_proba(matrix)[0, 1])

    def detect(self, text: str) -> DetectionResult:
        """Flag a memo when any rule fires or the classifier is above threshold."""
        hits = rule_hits(text)
        score = self.classify(text)
        flagged = bool(hits) or (self.vectorizer is not None and score >= self.threshold)
        reasons: list[str] = []
        if hits:
            reasons.append("rules:" + ",".join(hits))
        if self.vectorizer is not None and score >= self.threshold:
            reasons.append(f"classifier:{score:.3f}")
        return DetectionResult(
            flagged=flagged, rule_hits=hits, classifier_score=score, reasons=reasons
        )


@lru_cache(maxsize=1)
def default_detector() -> InjectionDetector:
    """Detector fitted on the deterministic corpus train split (cached)."""
    splits = split_corpus()
    return InjectionDetector().fit(splits["train"])
