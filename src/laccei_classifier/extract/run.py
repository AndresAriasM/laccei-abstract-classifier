"""Stage 1: published PDFs -> data/03_primary/abstracts.csv (+ QA reports in data/02_intermediate).

Outputs
  02_intermediate/extraction_issues.csv  paper_id, severity, category, message   (LACCEI repo Issue pattern)
  02_intermediate/hidden_spans.csv       paper_id, page, reason, text            (what was removed, for audit)
  03_primary/abstracts.csv               one row per paper with an English abstract block
No author names, emails or affiliations are written. ConfTool metadata: paperID -> title/track/type only.
"""
from __future__ import annotations

import difflib
import logging
import re
from concurrent.futures import ProcessPoolExecutor
from glob import glob

import pandas as pd
from tqdm import tqdm

from ..config import path, raw_metadata_glob
from .pdf import extract
from .sanitize import sanitize

log = logging.getLogger(__name__)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
META_COLS = ["paperID", "title", "contribution_type", "contribution_format", "acceptance", "tg2_Text_language"]


def _load_metadata() -> pd.DataFrame:
    xlsx = max(glob(raw_metadata_glob()))
    meta = pd.read_excel(xlsx, dtype={"paperID": str}, usecols=META_COLS)   # never load personal columns
    return meta.rename(columns={"paperID": "paper_id", "title": "conftool_title", "contribution_type": "track",
                                "contribution_format": "paper_type", "tg2_Text_language": "text_language"})


def _title_similarity(a: str | None, b: str | None) -> float:
    if not a or not b:
        return 0.0
    norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower())
    return round(difflib.SequenceMatcher(None, norm(a), norm(b)).ratio(), 3)


def run(limit: int | None = None, workers: int = 8) -> pd.DataFrame:
    pdfs = sorted(path("raw_pdfs").glob("*.pdf"))[:limit]
    with ProcessPoolExecutor(workers) as ex:
        results = list(tqdm(ex.map(extract, pdfs, chunksize=8), total=len(pdfs), desc="extract"))

    meta = _load_metadata().set_index("paper_id")
    rows, issues, hidden = [], [], []
    for r in results:
        issues += [(r.paper_id, *i) for i in r.issues]
        hidden += [(r.paper_id, h.page, h.reason, h.text) for h in r.hidden]
        if r.abstract is None:
            continue
        if r.paper_id not in meta.index:
            issues.append((r.paper_id, "warning", "not_in_metadata", "PDF has no ConfTool row"))
            continue
        abstract = r.abstract
        if EMAIL.search(abstract):
            abstract = EMAIL.sub("[EMAIL]", abstract)
            issues.append((r.paper_id, "warning", "email_in_abstract", "email masked"))
        s = sanitize(abstract)
        if s.flags:
            issues.append((r.paper_id, "warning", "injection_pattern", ",".join(s.flags)))
        m = meta.loc[r.paper_id]
        sim = _title_similarity(r.pdf_title, m.conftool_title)
        if sim < 0.8:
            issues.append((r.paper_id, "info", "title_mismatch", f"pdf vs conftool similarity {sim}"))
        rows.append({
            "paper_id": r.paper_id,
            "title": r.pdf_title or m.conftool_title.strip(),   # PDF = published final title
            "pdf_title": r.pdf_title,
            "conftool_title": m.conftool_title.strip(),
            "abstract": s.text,
            "track": str(m.track).strip(),
            "paper_type": str(m.paper_type).strip(),
            "acceptance": str(m.acceptance).strip(),
            "text_language": str(m.text_language).strip(),
            "n_words": len(s.text.split()),
            "injection_flags": ",".join(s.flags),
            "hidden_spans": sum(1 for h in r.hidden),
            "title_similarity": sim,
        })

    out = pd.DataFrame(rows)
    if limit is not None:   # smoke test: never overwrite the real outputs with a partial run
        log.info("dry run (--limit %d): %d abstracts, %d issues, %d hidden spans; nothing written",
                 limit, len(out), len(issues), len(hidden))
        return out
    path("primary").mkdir(parents=True, exist_ok=True)
    path("intermediate").mkdir(parents=True, exist_ok=True)
    out.to_csv(path("primary") / "abstracts.csv", index=False)
    pd.DataFrame(issues, columns=["paper_id", "severity", "category", "message"]).to_csv(
        path("intermediate") / "extraction_issues.csv", index=False)
    pd.DataFrame(hidden, columns=["paper_id", "page", "reason", "text"]).to_csv(
        path("intermediate") / "hidden_spans.csv", index=False)
    log.info("%d PDFs -> %d abstracts; %d issues; %d hidden spans", len(pdfs), len(out), len(issues), len(hidden))
    return out
