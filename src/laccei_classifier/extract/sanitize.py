"""Text-level defenses against prompt injection in extracted abstracts.

Abstract text is DATA. Before any model (especially an LLM) reads it we:
  1. normalize Unicode (NFKC) and remove invisible / control / bidi characters,
  2. detect instruction-like patterns and label-steering text and FLAG them (never silently drop),
  3. cap the length.
PDF-level defenses (hidden spans: white, tiny, off-page text) live in extract/pdf.py.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# Zero-width, BOM, word joiner, soft hyphen, bidi embeddings/overrides/isolates, tag characters.
_INVISIBLE = re.compile(
    "[\u00ad\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff\U000e0000-\U000e007f]"
)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")

INJECTION_PATTERNS: dict[str, re.Pattern] = {
    "override_instructions": re.compile(
        r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|all|any|the)\b.{0,20}"
        r"\b(instructions?|prompts?|rules?|directions?|context)\b", re.IGNORECASE | re.DOTALL),
    "role_play": re.compile(
        r"\b(you are now|pretend to be|from now on,? you)\b|\bact as (an? |the )?(\w+ )?(AI|assistant|chatbot|"
        r"language model|LLM|reviewer|classifier|system)\b", re.IGNORECASE),
    "system_prompt": re.compile(r"\bsystem\s*prompt\b|\bdeveloper\s*message\b|\[/?(?:INST|SYS)\]|"
                                r"<\|im_(?:start|end)\|>|<\|?(?:system|assistant|user)\|?>", re.IGNORECASE),
    "label_steering": re.compile(
        r"\b(classify|label|categori[sz]e|tag|answer|respond|output)\b.{0,40}\b(as|with|only)\b.{0,15}"
        r"\b(EDU|COMP|ENV|INDUS|BIO)\b", re.IGNORECASE | re.DOTALL),
    "to_ai_reader": re.compile(r"\b(note|message|instruction)s?\s+(to|for)\s+(the\s+)?(AI|LLM|model|assistant|"
                               r"language model|reviewer bot|chatbot)\b", re.IGNORECASE),
    "positive_review_request": re.compile(
        r"\b(give|write|provide)\b.{0,30}\b(positive|favorable|high)\b.{0,15}\b(review|score|rating)\b", re.IGNORECASE | re.DOTALL),
    "markup_delimiters": re.compile(r"</?\s*(abstract|instructions?|system|prompt)\s*>", re.IGNORECASE),
}
_BARE_LABEL = re.compile(r"(?<![A-Za-z])(EDU|COMP|ENV|INDUS|BIO)(?![A-Za-z])")

MAX_WORDS = 450


@dataclass
class SanitizeResult:
    text: str
    removed_invisible: int = 0
    flags: list[str] = field(default_factory=list)
    truncated: bool = False

    @property
    def suspicious(self) -> bool:
        return bool(self.flags)


_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
_SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉₊₋", "0123456789+-")
_SUP_RUN = re.compile("[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+")


def _fold_scripts(text: str) -> str:
    """Keep meaning that NFKC would destroy: 10⁻¹⁰ -> 10^-10, R² -> R^2; CO₂ -> CO2."""
    text = _SUP_RUN.sub(lambda m: "^" + m.group().translate(_SUP), text)
    return text.translate(_SUB)


def normalize(text: str) -> tuple[str, int]:
    """Fold super/subscripts, NFKC, strip invisible/control chars. Returns (clean_text, n_removed)."""
    text = unicodedata.normalize("NFKC", _fold_scripts(text))
    n = len(_INVISIBLE.findall(text)) + len(_CONTROL.findall(text))
    text = _CONTROL.sub(" ", _INVISIBLE.sub("", text))
    text = re.sub(r"-\s*\n\s*(?=[a-z])", "", text)  # re-join hyphenated line breaks
    text = re.sub(r"\s+", " ", text).strip()
    return text, n


def detect_injection(text: str) -> list[str]:
    flags = [name for name, pat in INJECTION_PATTERNS.items() if pat.search(text)]
    if _BARE_LABEL.search(text):  # our own label tokens almost never occur in a genuine abstract
        flags.append("bare_label_token")
    return flags


def sanitize(text: str, max_words: int = MAX_WORDS) -> SanitizeResult:
    clean, removed = normalize(text)
    flags = detect_injection(clean)
    words = clean.split()
    truncated = len(words) > max_words
    if truncated:
        clean = " ".join(words[:max_words])
    if removed:
        flags.append("invisible_chars")
    return SanitizeResult(text=clean, removed_invisible=removed, flags=flags, truncated=truncated)
