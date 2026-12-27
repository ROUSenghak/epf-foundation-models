"""Inference that respects dependence between hours of a day and between neighbouring days."""
from __future__ import annotations

import numpy as np
from scipy import stats

from .paths import SEED


def block_days(n_days: int, block: int, B: int, seed: int = SEED) -> np.ndarray:
    """(B, n_days) day indices from a circular moving-block bootstrap."""
    rng = np.random.default_rng(seed)
    k = int(np.ceil(n_days / block))
    start = rng.integers(0, n_days, (B, k))
    return ((start[..., None] + np.arange(block)) % n_days).reshape(B, -1)[:, :n_days]


def paired_bootstrap(metric, y, a, b, block: int = 7, B: int = 1000, seed: int = SEED) -> dict:
    """metric(y, a) - metric(y, b) with a percentile interval. y, a, b: (days, 24); whole days are resampled together."""
    obs = metric(y.ravel(), a.ravel()) - metric(y.ravel(), b.ravel())
    d = np.array([metric(y[i].ravel(), a[i].ravel()) - metric(y[i].ravel(), b[i].ravel()) for i in block_days(len(y), block, B, seed)])
    d = d[np.isfinite(d)]
    p = 2 * min((np.sum(d <= 0) + 1) / (len(d) + 1), (np.sum(d >= 0) + 1) / (len(d) + 1))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": float(obs), "low": float(lo), "high": float(hi), "p": float(min(p, 1.0)), "B": len(d)}


def dm_hac(loss_a, loss_b, lag: int | None = None) -> dict:
    """Two-sided Diebold-Mariano test on daily losses, Newey-West variance. Positive mean = b has the lower loss."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    n = len(d)
    lag = int(np.floor(4 * (n / 100) ** (2 / 9))) if lag is None else lag
    e = d - d.mean()
    v = e @ e / n + 2 * sum((1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lag + 1))
    if v <= 0:
        return {"mean": float(d.mean()), "stat": 0.0, "p": 1.0, "n": n, "lag": lag}
    t = d.mean() / np.sqrt(v / n)
    return {"mean": float(d.mean()), "stat": float(t), "p": float(2 * stats.norm.sf(abs(t))), "n": n, "lag": lag}


def holm(p) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p, float)
    order, m = np.argsort(p), len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.minimum(adj, 1)
    return out
