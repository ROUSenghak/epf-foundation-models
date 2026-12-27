"""Forecasts that depend on the probability of a negative, normal or extreme-high hour.

Soft mixture: price = mix + sum_k pi_k(x) g_k(x), where g_k is a ridge regression of the mix's past errors on the hours that
turned out to be in regime k. Only the predicted probabilities pi_k are used for the day being forecast.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .models import month_starts


def probabilities(p_neg: np.ndarray, p_high: np.ndarray) -> np.ndarray:
    """(days, 24, 3): negative, normal, high. If the two detectors add up to more than 1 they are scaled down."""
    s = np.maximum(p_neg + p_high, 1.0)
    neg, high = p_neg / s, p_high / s
    return np.stack([neg, np.maximum(1 - neg - high, 0.0), high], axis=-1)


def forecasts(price, point, scale, regime, pi, inputs, days, first, last, train_from, alpha: float = 100.0) -> dict[str, np.ndarray]:
    """inputs: (days, 24, k) expert features. Returns soft, hard, mixture-median and oracle forecasts."""
    out = {k: np.full(price.shape, np.nan) for k in ("soft", "hard", "median", "oracle")}
    a0 = int(np.searchsorted(days, np.datetime64(train_from)))
    for a, b in month_starts(days, first, last):
        z = ((price - point) / scale)[a0:a].reshape(-1)
        x, r = inputs[a0:a].reshape(-1, inputs.shape[-1]), regime[a0:a].reshape(-1)
        ok = np.isfinite(z) & np.isfinite(r) & np.isfinite(x).all(1)
        z, x, r = z[ok], x[ok], r[ok].astype(int)
        sc = StandardScaler().fit(x)
        xn, s, w = sc.transform(inputs[a:b].reshape(-1, inputs.shape[-1])), scale[a:b].reshape(-1), pi[a:b].reshape(-1, 3)
        g = np.zeros((len(xn), 3))
        for k in range(3):
            if (r == k).sum() >= 20:
                g[:, k] = Ridge(alpha=alpha).fit(sc.transform(x[r == k]), z[r == k]).predict(xn)
        base, shape = point[a:b].reshape(-1), (b - a, 24)
        true = np.nan_to_num(regime[a:b].reshape(-1), nan=1).astype(int)
        out["soft"][a:b] = (base + s * (w * g).sum(1)).reshape(shape)
        out["hard"][a:b] = (base + s * g[np.arange(len(g)), w.argmax(1)]).reshape(shape)
        out["oracle"][a:b] = (base + s * g[np.arange(len(g)), true]).reshape(shape)
        # median of the mixture of the three empirical residual distributions
        o = np.argsort(z)
        n = np.maximum(np.bincount(r, minlength=3), 1)
        med = np.empty(len(base))
        for i in range(0, len(base), 200):
            cum = np.cumsum((w[i:i + 200] / n)[:, r[o]], axis=1)
            med[i:i + 200] = z[o][np.argmax(cum >= 0.5 * cum[:, -1:], axis=1)]
        out["median"][a:b] = (base + s * med).reshape(shape)
    return out
