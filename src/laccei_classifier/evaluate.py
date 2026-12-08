"""Stage 4: score every method's predictions against the human gold labels.

Metrics
  accuracy          pred == gold_primary
  macro_f1          mean F1 over the 5 labels (classes are imbalanced)
  per-class P/R/F1
  flexible_acc      pred in {gold_primary, gold_secondary}  (credit on genuinely interdisciplinary papers)
  secondary_hit     predicted secondary == gold_secondary, where gold_secondary exists
"""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from .config import params, path
from .labeling import read_gold


def load_gold() -> pd.DataFrame:
    return read_gold(path("primary") / "gold_labels.xlsx")


def score(pred: pd.DataFrame, gold: pd.DataFrame, method: str) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """pred: id, pred[, pred_secondary]. Returns (summary, per_class, confusion)."""
    labels = params()["labels"]
    m = gold.merge(pred, on="id", how="inner", validate="one_to_one")
    assert len(m) == len(gold), f"{method}: {len(gold) - len(m)} gold rows without prediction"
    y, yhat = m.gold_primary.astype(str), m.pred.astype(str)
    flex = ((yhat == y) | (yhat == m.gold_secondary.astype(str))).mean()
    summary = {"method": method, "n": len(m), "accuracy": round(accuracy_score(y, yhat), 3),
               "macro_f1": round(f1_score(y, yhat, labels=labels, average="macro", zero_division=0), 3),
               "flexible_acc": round(float(flex), 3)}
    if "pred_secondary" in m:
        has = m.gold_secondary.notna()
        summary["secondary_hit"] = round(float((m.loc[has, "pred_secondary"] == m.loc[has, "gold_secondary"]).mean()), 3)
    p, r, f, s = precision_recall_fscore_support(y, yhat, labels=labels, zero_division=0)
    per_class = pd.DataFrame({"method": method, "label": labels, "precision": p.round(3), "recall": r.round(3),
                              "f1": f.round(3), "support": s})
    cm = pd.DataFrame(confusion_matrix(y, yhat, labels=labels), index=[f"gold_{lab}" for lab in labels],
                      columns=[f"pred_{lab}" for lab in labels])
    return summary, per_class, cm


PRED_FILES = {"keywords": "keyword_preds.csv", "deberta_zeroshot": "deberta_zeroshot_preds.csv",
              "scibert_finetuned": "scibert_preds.csv", "gemini_zero": "gemini_zero_preds.csv",
              "gemini_few": "gemini_few_preds.csv"}


def run() -> pd.DataFrame:
    """Score every prediction file present in 07_model_output; write tables to 08_reporting."""
    gold = load_gold()
    out = path("reporting")
    out.mkdir(parents=True, exist_ok=True)
    summaries, per_class = [], []
    for method, fname in PRED_FILES.items():
        f = path("model_output") / fname
        if not f.exists():
            continue
        s, pc, cm = score(pd.read_csv(f, dtype=str), gold, method)
        summaries.append(s)
        per_class.append(pc)
        cm.to_csv(out / f"confusion_{method}.csv")
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "metrics_summary.csv", index=False)
    pd.concat(per_class).to_csv(out / "metrics_per_class.csv", index=False)
    return summary
