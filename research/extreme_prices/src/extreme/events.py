"""Event definitions. Every threshold used for day D is computed from prices of days <= D-1 only."""
from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_threshold(price: np.ndarray, window: int = 90, q: float = 0.99) -> np.ndarray:
    """u_d = empirical q-quantile of the hourly prices of the `window` complete days before day d. NaN during warm-up."""
    out = np.full(len(price), np.nan)
    for d in range(window, len(price)):
        out[d] = np.quantile(price[d - window:d], q)
    return out


def label_high(price: np.ndarray, u) -> np.ndarray:
    """1 if price > u, 0 otherwise, NaN where the threshold is undefined. u: scalar or one value per day."""
    u = np.broadcast_to(np.asarray(u, dtype=float), (len(price),))[:, None]
    return np.where(np.isnan(u), np.nan, (price > u).astype(float))


def label_low(price: np.ndarray, u) -> np.ndarray:
    u = np.broadcast_to(np.asarray(u, dtype=float), (len(price),))[:, None]
    return np.where(np.isnan(u), np.nan, (price < u).astype(float))


def label_jump(price: np.ndarray, window: int = 90, q: float = 0.99, up: bool = True) -> np.ndarray:
    """Extreme hour-to-hour change, against the rolling quantile of past changes. Hour 0 is compared with 23:00 of D-1."""
    flat = price.ravel()
    diff = np.diff(flat, prepend=flat[0]).reshape(price.shape) * (1 if up else -1)
    return label_high(diff, rolling_threshold(diff, window, q))


def episodes(label: np.ndarray, price: np.ndarray, days: pd.DatetimeIndex, threshold=None, max_gap: int = 0) -> pd.DataFrame:
    """Group extreme hours into episodes: runs separated by more than `max_gap` normal hours. Runs may cross midnight.

    severity = sum of |price - threshold| over the extreme hours of the episode (EUR/MWh x h).
    """
    y = np.nan_to_num(label).ravel().astype(bool)
    at = np.flatnonzero(y)
    cols = ["start", "end", "first", "last", "hours", "span", "peak", "trough", "severity"]
    if not len(at):
        return pd.DataFrame(columns=cols)
    p = price.ravel()
    u = np.zeros_like(p) if threshold is None else np.repeat(np.broadcast_to(np.asarray(threshold, float), len(price)), 24)
    rows = []
    for g in np.split(at, np.flatnonzero(np.diff(at) > max_gap + 1) + 1):
        rows.append({"start": days[g[0] // 24] + pd.Timedelta(hours=int(g[0] % 24)),
                     "end": days[g[-1] // 24] + pd.Timedelta(hours=int(g[-1] % 24)),
                     "first": int(g[0]), "last": int(g[-1]), "hours": len(g), "span": int(g[-1] - g[0] + 1),
                     "peak": p[g].max(), "trough": p[g].min(), "severity": float(np.abs(p[g] - u[g]).sum())})
    return pd.DataFrame(rows, columns=cols)


def regimes(price: np.ndarray, u: np.ndarray) -> np.ndarray:
    """0 = negative (p < 0), 1 = normal (0 <= p <= u), 2 = extreme high (p > u). Exclusive and exhaustive when u >= 0."""
    if np.nanmin(u) < 0:
        raise ValueError("a negative high-price threshold would make the regimes overlap")
    r = np.where(price < 0, 0, np.where(price > u[:, None], 2, 1)).astype(float)
    r[np.isnan(u)] = np.nan
    return r
