"""Transformer approach 2 (bonus): SciBERT + classification head, fine-tuned on LACCEI 2026 abstracts.

Training labels are WEAK: the official track mapped to a block (track_block), not human gold. Gold labels
agree with track_block on only ~73% of the eval set, so this model learns to imitate track assignment.
The frozen eval set (60) and few-shot examples (5) are excluded from training and validation.

Hyperparameters fixed before looking at eval results (no tuning on the eval set):
  max_len 384 (abstracts ~180 words ~ 260 tokens), 4 epochs, AdamW lr 2e-5, wd 0.01, batch 16,
  linear warmup 10%, class-weighted cross-entropy (BIO is 9% of train), seed 42.
  Model selection: best epoch by macro-F1 on a 10% stratified validation split of the TRAIN pool.
"""
from __future__ import annotations

import logging
import random

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from ..config import params, path

log = logging.getLogger(__name__)
HP = {"max_len": 384, "epochs": 4, "lr": 2e-5, "weight_decay": 0.01, "batch": 16, "warmup": 0.1, "seed": 42,
      "val_frac": 0.1}


def _device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _seed(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def _batches(tok, texts, labels, bs, shuffle):
    idx = list(range(len(texts)))

    def collate(ix):
        enc = tok([texts[i] for i in ix], truncation=True, max_length=HP["max_len"], padding=True,
                  return_tensors="pt")
        if labels is not None:
            enc["labels"] = torch.tensor([labels[i] for i in ix])
        return enc
    return DataLoader(idx, batch_size=bs, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def _predict_proba(model, tok, texts) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for b in _batches(tok, texts, None, 32, False):
        out.append(torch.softmax(model(**{k: v.to(dev) for k, v in b.items()}).logits, -1).cpu().numpy())
    return np.concatenate(out)


def train(train_df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    labels = params()["labels"]
    lab2id = {lab: i for i, lab in enumerate(labels)}
    _seed(HP["seed"])
    tr, va = train_test_split(train_df, test_size=HP["val_frac"], stratify=train_df.track_block,
                              random_state=HP["seed"])
    base = params()["models"]["scibert_base"]
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=lab2id).to(_device())

    y_tr = tr.track_block.map(lab2id).tolist()
    counts = np.bincount(y_tr, minlength=len(labels))
    weights = torch.tensor(len(y_tr) / (len(labels) * counts), dtype=torch.float, device=_device())
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    loader = _batches(tok, tr.abstract.tolist(), y_tr, HP["batch"], True)
    opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
    steps = len(loader) * HP["epochs"]
    sched = get_linear_schedule_with_warmup(opt, int(HP["warmup"] * steps), steps)

    out_dir = path("models") / "scibert_laccei"
    history, best = [], -1.0
    for epoch in range(1, HP["epochs"] + 1):
        model.train()
        total = 0.0
        for b in loader:
            b = {k: v.to(_device()) for k, v in b.items()}
            y = b.pop("labels")
            loss = loss_fn(model(**b).logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            total += loss.item()
        proba = _predict_proba(model, tok, va.abstract.tolist())
        pred = [labels[i] for i in proba.argmax(1)]
        f1 = f1_score(va.track_block, pred, labels=labels, average="macro")
        acc = float((va.track_block.values == np.array(pred)).mean())
        history.append({"epoch": epoch, "train_loss": round(total / len(loader), 4), "val_acc": round(acc, 3),
                        "val_macro_f1": round(f1, 3)})
        log.info("epoch %d %s", epoch, history[-1])
        if f1 > best:
            best = f1
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
    return pd.DataFrame(history), str(out_dir)


def predict(texts: list[str], model_dir: str | None = None) -> pd.DataFrame:
    labels = params()["labels"]
    model_dir = model_dir or str(path("models") / "scibert_laccei")
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(_device())
    proba = _predict_proba(model, tok, texts)
    order = proba.argsort(1)[:, ::-1]
    return pd.DataFrame({
        "pred": [labels[o[0]] for o in order], "pred_secondary": [labels[o[1]] for o in order],
        "conf": proba.max(1).round(4), **{f"score_{lab}": proba[:, i].round(4) for i, lab in enumerate(labels)}})
