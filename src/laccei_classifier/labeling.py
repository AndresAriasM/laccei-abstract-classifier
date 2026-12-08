"""Human gold-label workbook: build it for a reviewer, read it back for evaluation.

The reviewer fills gold_primary (required) and gold_secondary (optional) from dropdowns.
Claude's proposal is shown for reference only; the gold label is the reviewer's decision.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from .config import params

COLUMNS = ["id", "paper_id", "title", "abstract", "track_oficial", "propuesta_claude", "confianza",
           "motivo_propuesta", "gold_primary", "gold_secondary", "notas"]
WIDTHS = {"id": 6, "paper_id": 9, "title": 35, "abstract": 90, "track_oficial": 28, "propuesta_claude": 11,
          "confianza": 10, "motivo_propuesta": 45, "gold_primary": 13, "gold_secondary": 13, "notas": 35}


def build_gold_sheet(evalset: pd.DataFrame, proposal: pd.DataFrame, out: Path) -> None:
    labels = params()["labels"]
    df = evalset.merge(proposal, on="id", how="left")
    wb = Workbook()
    ws = wb.active
    ws.title = "gold_labels"
    ws.append(COLUMNS)
    for r in df.itertuples():
        ws.append([r.id, r.paper_id, r.title, r.abstract, r.track, r.proposed_gold, r.confidence, r.reason,
                   None, None, None])

    head_fill, you_fill = PatternFill("solid", fgColor="1F3864"), PatternFill("solid", fgColor="FFF2CC")
    for c in ws[1]:
        c.font, c.fill = Font(bold=True, color="FFFFFF"), head_fill
    for i, name in enumerate(COLUMNS, start=1):
        col = ws.cell(row=1, column=i).column_letter
        ws.column_dimensions[col].width = WIDTHS[name]
        for cell in ws[col][1:]:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if name in ("gold_primary", "gold_secondary", "notas"):
                cell.fill = you_fill
    low = PatternFill("solid", fgColor="F8CBAD")
    for row in ws.iter_rows(min_row=2):
        if row[COLUMNS.index("confianza")].value == "low":
            row[COLUMNS.index("confianza")].fill = low

    n = ws.max_row
    prim = DataValidation(type="list", formula1=f'"{",".join(labels)}"', allow_blank=True)
    sec = DataValidation(type="list", formula1=f'"{",".join(labels)}"', allow_blank=True)
    ws.add_data_validation(prim)
    ws.add_data_validation(sec)
    col = {name: ws.cell(row=1, column=i + 1).column_letter for i, name in enumerate(COLUMNS)}
    prim.add(f"{col['gold_primary']}2:{col['gold_primary']}{n}")
    sec.add(f"{col['gold_secondary']}2:{col['gold_secondary']}{n}")
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions

    guide = wb.create_sheet("instrucciones")
    for line in [
        ["Gold labels: la respuesta correcta, decidida por el revisor humano."],
        ["Regla:", params()["labeling_rule"]],
        ["gold_primary", "Obligatoria. Elige del desplegable: " + ", ".join(labels)],
        ["gold_secondary", "Opcional. Solo si el abstract tiene un segundo tema fuerte. Distinta de la primaria."],
        ["propuesta_claude", "Solo referencia. No es el gold label. En rojo: confianza baja (casos límite)."],
        ["track_oficial", "Track asignado en la conferencia. Tampoco es el gold label."],
        ["notas", "Libre: por qué decidiste distinto, dudas. Útil para el análisis de errores."],
    ]:
        guide.append(line)
    guide.column_dimensions["A"].width, guide.column_dimensions["B"].width = 18, 120
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)


def read_gold(path: Path) -> pd.DataFrame:
    """Return id, gold_primary, gold_secondary; validates values against the label set."""
    ws = load_workbook(path, read_only=True)["gold_labels"]
    rows = list(ws.values)
    df = pd.DataFrame(rows[1:], columns=rows[0])[["id", "gold_primary", "gold_secondary", "notas"]]
    labels = set(params()["labels"])
    for c in ("gold_primary", "gold_secondary"):
        df[c] = df[c].astype("string").str.strip().str.upper().replace({"": pd.NA})
        bad = df[df[c].notna() & ~df[c].isin(labels)]
        if len(bad):
            raise ValueError(f"invalid {c} in rows {bad.id.tolist()}")
    same = df[df.gold_primary.notna() & (df.gold_primary == df.gold_secondary)]
    if len(same):
        raise ValueError(f"gold_secondary equals gold_primary in rows {same.id.tolist()}")
    return df
