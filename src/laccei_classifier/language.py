"""Stage 2: language detection with two independent detectors.

  - transformer: papluca/xlm-roberta-base-language-detection (XLM-R fine-tuned on 20 languages)
  - library:     lingua (n-gram statistics), restricted to LACCEI languages (en, es, pt, fr)

Decision logic follows choose_locale() from the central LACCEI repo (branch feat/locale-desde-metadatos):
a language is accepted only when confident; otherwise the row is flagged with a reason code.
  agree + both confident             -> lang, reason "agree"
  agree + one below min_confidence   -> lang, reason "agree_low_confidence"
  disagree                           -> transformer's language, reason "disagree"  (flagged for review)
"""
from __future__ import annotations

import logging

import pandas as pd
import torch
from lingua import Language, LanguageDetectorBuilder
from transformers import pipeline

from .config import params, path

log = logging.getLogger(__name__)
MIN_CONFIDENCE = 0.90
LINGUA_LANGS = {Language.ENGLISH: "en", Language.SPANISH: "es", Language.PORTUGUESE: "pt", Language.FRENCH: "fr"}


def _device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def detect_xlmr(texts: list[str], batch_size: int = 16) -> list[tuple[str, float]]:
    clf = pipeline("text-classification", model=params()["models"]["language"], device=_device())
    out = clf(texts, batch_size=batch_size, truncation=True, max_length=512)
    return [(o["label"], round(float(o["score"]), 4)) for o in out]


def detect_lingua(texts: list[str]) -> list[tuple[str, float]]:
    det = LanguageDetectorBuilder.from_languages(*LINGUA_LANGS).with_preloaded_language_models().build()
    res = []
    for t in texts:
        conf = det.compute_language_confidence_values(t)
        top = conf[0]
        res.append((LINGUA_LANGS[top.language], round(top.value, 4)))
    return res


def decide(x_lang: str, x_conf: float, l_lang: str, l_conf: float,
           min_conf: float = MIN_CONFIDENCE) -> tuple[str, str]:
    if x_lang == l_lang:
        reason = "agree" if min(x_conf, l_conf) >= min_conf else "agree_low_confidence"
        return x_lang, reason
    return x_lang, "disagree"


def run(column: str = "abstract") -> pd.DataFrame:
    f = path("primary") / "abstracts.csv"
    df = pd.read_csv(f, dtype={"paper_id": str})
    texts = df[column].fillna("").tolist()
    log.info("language: %d texts, transformer on %s", len(texts), _device())
    xl = detect_xlmr(texts)
    li = detect_lingua(texts)
    df["lang_xlmr"], df["lang_xlmr_conf"] = zip(*xl)
    df["lang_lingua"], df["lang_lingua_conf"] = zip(*li)
    df["lang"], df["lang_reason"] = zip(*(decide(a, b, c, d) for (a, b), (c, d) in zip(xl, li)))
    # title language too: Spanish titles in English-abstract papers are a metadata QA signal
    tl = detect_lingua(df["title"].fillna("").tolist())
    df["title_lang"] = [t[0] for t in tl]
    df.to_csv(f, index=False)
    report_missing_abstracts()
    log.info("lang: %s | reasons: %s", df.lang.value_counts().to_dict(), df.lang_reason.value_counts().to_dict())
    return df


def report_missing_abstracts() -> pd.DataFrame:
    """QA list for chairs: papers with no English abstract block, with the language of page 1.

    Stores only language + detected headings; never page text (page 1 carries author names/emails).
    LACCEI rule: title + abstract in English on page 1. status:
      rule_violation  page 1 is not English
      manual_review   page 1 looks English but no Abstract block was found (unusual layout/heading)
    """
    import re

    import pymupdf

    issues = pd.read_csv(path("intermediate") / "extraction_issues.csv", dtype=str)
    ids = issues.loc[issues.category == "no_english_abstract", "paper_id"].tolist()
    heading = re.compile(r"(?im)^[ \t]*(abstract\w*|resumen|resumo|r[ée]sum[ée]|summary|introduc\w*)\b")
    rows = []
    for pid in ids:
        page = pymupdf.open(path("raw_pdfs") / f"Contribution_{pid}_final_a.pdf")[0].get_text()
        lang, conf = detect_lingua([" ".join(page.split()[:300])])[0]
        heads = sorted({h.lower() for h in heading.findall(page)})
        rows.append({"paper_id": pid, "page1_lang": lang, "page1_lang_conf": conf, "headings_found": "|".join(heads),
                     "status": "rule_violation" if lang != "en" else "manual_review"})
    out = pd.DataFrame(rows)
    path("reporting").mkdir(parents=True, exist_ok=True)
    out.to_csv(path("reporting") / "no_english_abstract.csv", index=False)
    log.info("no-English-abstract report: %s", out.status.value_counts().to_dict())
    return out
