"""Older approach: keyword rules (bag of words, no order, no context).

Counts substring occurrences of each label's keywords; the label with most hits wins,
ties broken by the label order in params.yaml (EDU, COMP, ENV, INDUS, BIO).
"""
from __future__ import annotations

from ..config import params


def keyword_counts(text: str) -> dict[str, int]:
    t = text.lower()
    return {lab: sum(t.count(k) for k in kws) for lab, kws in params()["keywords"].items()}


def keyword_label(text: str) -> str:
    counts = keyword_counts(text)
    best = max(counts.values())
    return next(lab for lab in params()["labels"] if counts[lab] == best)
