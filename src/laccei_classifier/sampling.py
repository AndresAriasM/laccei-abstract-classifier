"""Draw the evaluation set and few-shot examples, stratified by the official track.

The track is used ONLY to stratify (track_block); it is never the gold label.
Within a block, papers are drawn round-robin across tracks so no single track dominates.
Everything not sampled becomes the training pool for SciBERT (weak labels = track_block).
"""
from __future__ import annotations

import random

import pandas as pd

from .config import params


def _round_robin(group: pd.DataFrame, n: int, rng: random.Random) -> list:
    pools = {t: rng.sample(list(g.index), len(g)) for t, g in group.groupby("track")}
    order = sorted(pools)
    rng.shuffle(order)
    picked: list = []
    while len(picked) < n and any(pools.values()):
        for t in order:
            if pools[t] and len(picked) < n:
                picked.append(pools[t].pop())
    return picked


def train_pool(df: pd.DataFrame, frozen: pd.DataFrame) -> pd.DataFrame:
    """Everything except the frozen eval + few-shot papers. Use this after the first split:
    the eval set is FROZEN (gold labels are attached to it) and must never be re-drawn."""
    df = df.copy()
    df["track_block"] = df["track"].map(params()["track_to_label"])
    df = df.dropna(subset=["track_block"])
    return df[~df.paper_id.astype(str).isin(set(frozen.paper_id.astype(str)))].reset_index(drop=True)


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """First-time split only. Return (fewshot, eval, train)."""
    cfg = params()["sampling"]
    df = df.copy()
    df["track_block"] = df["track"].map(params()["track_to_label"])
    df = df.dropna(subset=["track_block"])
    rng = random.Random(cfg["seed"])
    n_fs, n_ev = cfg["fewshot_per_label"], cfg["eval_per_label"]

    fewshot, evalset = [], []
    for block in params()["labels"]:
        ids = _round_robin(df[df.track_block == block], n_fs + n_ev, rng)
        fewshot += ids[:n_fs]
        evalset += ids[n_fs:]

    fs = df.loc[fewshot].reset_index(drop=True)
    ev = df.loc[evalset].sample(frac=1, random_state=cfg["seed"]).reset_index(drop=True)
    train = df.drop(index=fewshot + evalset).reset_index(drop=True)
    ev.insert(0, "id", [f"A{i:02d}" for i in range(1, len(ev) + 1)])
    fs.insert(0, "id", [f"FS-{b}" for b in fs.track_block])
    assert not (set(fs.paper_id) | set(ev.paper_id)) & set(train.paper_id), "leakage into train"
    return fs, ev, train
