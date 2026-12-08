"""PDF-level extraction of title + English abstract, with hidden-text removal.

Defense: text a human reader cannot see is removed BEFORE extraction and reported:
  - invisible render mode (PDF text render mode 3) or zero opacity
  - white / near-white fill color
  - font size below MIN_FONT_PT
  - glyphs outside the visible page area
Hidden spans are found with PyMuPDF's text trace, then redacted from an in-memory copy of the page,
so the extracted text is exactly what a reader sees. Nothing is written back to the PDF.

Reused from the central LACCEI repo (src/transformation/page_strategies.py, text_cleaner.py,
isbn_stamper.py): cover-block markers, running-header pattern, contribution-id regex.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from .sanitize import detect_injection

MIN_FONT_PT = 4.0
WHITE = 0.95          # fill color component threshold (RGB/gray); CMYK white = all components ~0
PAGES_TO_READ = 2     # LACCEI rule: title + English abstract on page 1 (page 2 when a Spanish Resumen comes first)

# --- reused patterns (LACCEI repo) -------------------------------------------------------------
CONTRIBUTION_ID = re.compile(r"contribution[_-](\d+)", re.IGNORECASE)                       # isbn_stamper.py:37
LACCEI_HEADER = re.compile(r"\d+\w{0,3}\s+LACCEI\s+International.*?20\d{2}", re.IGNORECASE | re.DOTALL)  # text_cleaner.py
# page_strategies.py:36 — marker must START a line and be followed by a separator (avoids prose matches)
# Start of line, then "Abstract"/"Abstracts" followed by: a separator (: - en/em dash, minus sign, _ .),
# OR end of line (heading on its own line), OR directly a capital letter ("AbstractFinding ...").
ABSTRACT_START = re.compile(
    r"(?:^|\n)[ \t]*(?i:abstracts?)(?:[ \t]*[:\-\u2013\u2014\u2212_.]+[ \t]*|[ \t]*\n|[ \t]*(?=[A-Z]))")
LEADING_MARKER = re.compile(r"^\s*(?i:abstracts?)\s*[:\-\u2013\u2014\u2212_.]*\s*")
BLOCK_END = re.compile(
    r"(?:^|\n)[ \t]*(?:keywords?|key\s*-?\s*words?|palabras\s+claves?|palavras[-\s]chave|index\s+terms|resumen|resumo)"
    r"[ \t]*[:\-–—.]|(?:^|\n)[ \t]*I\.?\s+INTRODUC", re.IGNORECASE)
# LACCEI template instructions that authors sometimes leave in the final PDF
TEMPLATE_RESIDUE = re.compile(r"cover\s+page\b|solo\s+para\s+art[ií]culos|^\s*-{5,}\s*$", re.IGNORECASE)


@dataclass
class HiddenSpan:
    page: int
    reason: str
    text: str


@dataclass
class Extraction:
    paper_id: str
    pdf_title: str | None
    abstract: str | None
    hidden: list[HiddenSpan] = field(default_factory=list)
    issues: list[tuple[str, str, str]] = field(default_factory=list)   # (severity, category, message)


def _is_white(color: tuple, colorspace: int) -> bool:
    if not color:
        return False
    if colorspace == 4 or len(color) == 4:              # CMYK
        return all(c <= 1 - WHITE for c in color)
    return all(c >= WHITE for c in color)


def hidden_spans(page: pymupdf.Page) -> list[tuple[pymupdf.Rect, str, str]]:
    """Return (bbox, reason, text) for every text span a reader cannot see."""
    out = []
    area = page.rect
    for s in page.get_texttrace():
        text = "".join(chr(c[0]) for c in s["chars"]).strip()
        if not text:
            continue
        bbox = pymupdf.Rect(s["bbox"])
        if s.get("type") == 3 or s.get("opacity", 1) == 0:
            reason = "invisible_render_mode"
        elif _is_white(s.get("color", ()), s.get("colorspace", 3)):
            reason = "white_text"
        elif s["size"] < MIN_FONT_PT:
            reason = "tiny_font"
        elif not bbox.intersects(area):
            reason = "off_page"
        else:
            continue
        out.append((bbox, reason, text))
    return out


def visible_text(doc: pymupdf.Document, pno: int) -> tuple[str, list[HiddenSpan], list[dict]]:
    """Text of page `pno` with hidden spans redacted. Also returns visible span dicts (for title fonts)."""
    page = doc[pno]
    spans = hidden_spans(page)
    if spans:
        tmp = pymupdf.open()
        tmp.insert_pdf(doc, from_page=pno, to_page=pno)
        p = tmp[0]
        for bbox, _, _ in spans:
            if bbox.intersects(p.rect):
                p.add_redact_annot(bbox)
        p.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
        page = p
    text = page.get_text("text")
    blocks = page.get_text("dict")["blocks"]
    vis = [s for b in blocks for line in b.get("lines", []) for s in line["spans"] if s["text"].strip()]
    return text, [HiddenSpan(pno + 1, r, t[:200]) for _, r, t in spans], vis


def guess_title(spans: list[dict], abstract_y: float | None) -> str | None:
    """Largest-font text above the abstract on page 1 (skips the small running header)."""
    cands = [s for s in spans if abstract_y is None or s["bbox"][1] < abstract_y]
    cands = [s for s in cands if not LACCEI_HEADER.search(s["text"]) and not TEMPLATE_RESIDUE.search(s["text"])
             and len(s["text"].strip()) > 1]
    if not cands:
        return None
    top = max(s["size"] for s in cands)
    title = " ".join(s["text"].strip() for s in cands if abs(s["size"] - top) < 0.6)
    return re.sub(r"\s+", " ", title).strip() or None


def slice_abstract(text: str) -> str | None:
    text = LACCEI_HEADER.sub(" ", text)
    for m in ABSTRACT_START.finditer(text):
        rest = text[m.end():]
        end = BLOCK_END.search(rest)
        body = rest[: end.start()] if end else rest[:4000]
        body = LEADING_MARKER.sub("", body)   # heading repeated ("ABSTRACT\nAbstract- ...")
        if len(body.split()) >= 30:
            return body
    return None


def extract(pdf: Path) -> Extraction:
    m = CONTRIBUTION_ID.search(pdf.name)
    res = Extraction(paper_id=m.group(1) if m else pdf.stem, pdf_title=None, abstract=None)
    try:
        doc = pymupdf.open(pdf)
    except Exception as e:  # noqa: BLE001 - any unreadable PDF must become an issue row, not crash the batch
        res.issues.append(("error", "unreadable_pdf", str(e)[:200]))
        return res

    texts, first_spans = [], []
    for pno in range(min(PAGES_TO_READ, doc.page_count)):
        text, hidden, spans = visible_text(doc, pno)
        texts.append(text)
        res.hidden += hidden
        if pno == 0:
            first_spans = spans
    full = "\n".join(texts)

    res.abstract = slice_abstract(full)
    abs_y = None
    hits = [s["bbox"][1] for s in first_spans if re.match(r"\s*(abstract|resumen)\b", s["text"], re.IGNORECASE)]
    if hits:
        abs_y = min(hits)
    res.pdf_title = guess_title(first_spans, abs_y)

    if res.hidden:
        # severity: hidden instructions > long hidden text (template residue, duplicated abstracts) > short artifacts
        # (ORCID links, superscripts, figure labels)
        kinds = sorted({h.reason for h in res.hidden})
        joined = " ".join(h.text for h in res.hidden)
        inj = detect_injection(joined)
        long_spans = [h for h in res.hidden if len(h.text.split()) >= 4]
        if inj:
            res.issues.append(("error", "hidden_injection", f"{','.join(inj)} in hidden text ({', '.join(kinds)})"))
        elif long_spans:
            res.issues.append(("warning", "hidden_text_removed",
                               f"{len(long_spans)} long hidden spans: {', '.join(kinds)}"))
        else:
            res.issues.append(("info", "hidden_artifacts_removed", f"{len(res.hidden)} short spans: {', '.join(kinds)}"))
    if res.abstract is None:
        res.issues.append(("warning", "no_english_abstract", "no 'Abstract' block found on pages 1-2"))
    if res.pdf_title is None:
        res.issues.append(("info", "no_title_detected", "could not infer title from font sizes"))
    return res
