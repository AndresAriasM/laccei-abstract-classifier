"""Transformer approach 1: zero-shot classification via NLI (Yin et al., 2019).

Each abstract is the premise; each label becomes a hypothesis built from its description in params.yaml.
The model scores entailment per hypothesis; scores are normalized across the 5 labels (single-label task).
Top-1 = predicted label, top-2 = predicted secondary label. No training on LACCEI data.
"""
from __future__ import annotations

import logging

import pandas as pd
import torch
from transformers import pipeline

from ..config import params

log = logging.getLogger(__name__)
HYPOTHESIS = "The main problem this engineering paper solves is about {}."


def _device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def classify(texts: list[str], model: str | None = None, template: str = HYPOTHESIS,
             batch_size: int = 4) -> pd.DataFrame:
    p = params()
    model = model or p["models"]["zeroshot"]
    desc = p["label_descriptions"]
    cand = [desc[lab] for lab in p["labels"]]
    back = {desc[lab]: lab for lab in p["labels"]}
    clf = pipeline("zero-shot-classification", model=model, device=_device())
    log.info("zero-shot %s on %s: %d texts", model, _device(), len(texts))
    rows = []
    for out in clf(texts, candidate_labels=cand, hypothesis_template=template, multi_label=False,
                   batch_size=batch_size, truncation=True):
        scores = {back[lbl]: round(float(s), 4) for lbl, s in zip(out["labels"], out["scores"])}
        ranked = sorted(scores, key=scores.get, reverse=True)
        rows.append({"pred": ranked[0], "pred_secondary": ranked[1], "conf": scores[ranked[0]],
                     **{f"score_{lab}": scores[lab] for lab in p["labels"]}})
    return pd.DataFrame(rows)
