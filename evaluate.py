"""Ranking metrics for top-K retrieval."""
from __future__ import annotations

import numpy as np


def recall_at_k(ranked: list[np.ndarray], truth: list[int], k: int) -> float:
    return float(np.mean([t in r[:k] for r, t in zip(ranked, truth)]))


def ndcg_at_k(ranked: list[np.ndarray], truth: list[int], k: int) -> float:
    s = 0.0
    for r, t in zip(ranked, truth):
        hit = np.flatnonzero(r[:k] == t)
        if len(hit):
            s += 1.0 / np.log2(hit[0] + 2)
    return s / len(truth)


def mrr_at_k(ranked: list[np.ndarray], truth: list[int], k: int) -> float:
    s = 0.0
    for r, t in zip(ranked, truth):
        hit = np.flatnonzero(r[:k] == t)
        if len(hit):
            s += 1.0 / (hit[0] + 1)
    return s / len(truth)


def catalog_coverage(ranked: list[np.ndarray], n_items: int, k: int) -> float:
    seen = set()
    for r in ranked:
        seen.update(r[:k].tolist())
    return len(seen) / n_items


def popularity_bias(ranked: list[np.ndarray], popularity: np.ndarray,
                    k: int) -> float:
    """Mean popularity percentile of recommended items. 0.5 = unbiased."""
    pct = popularity.argsort().argsort() / (len(popularity) - 1)
    return float(np.mean([pct[r[:k]].mean() for r in ranked]))


def intra_list_diversity(ranked: list[np.ndarray], emb: np.ndarray,
                         k: int) -> float:
    """1 - mean pairwise cosine within each recommendation list."""
    vals = []
    for r in ranked:
        v = emb[r[:k]]
        if len(v) < 2:
            continue
        s = v @ v.T
        iu = np.triu_indices(len(v), 1)
        vals.append(1.0 - float(s[iu].mean()))
    return float(np.mean(vals))
