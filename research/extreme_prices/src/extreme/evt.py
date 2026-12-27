"""Extreme value tools: peaks over threshold, block maxima, clustering, and forecast distributions with a Pareto tail.

Three different things are kept apart: the probability of an event P(P > u), the size of the excess given an event
E(P - u | P > u), and their product, the expected excess.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as st

from .models import month_starts

Z80 = 2 * st.norm.ppf(0.9)                     # width of a normal 80% range in standard deviations


def fit_gpd(excess: np.ndarray) -> tuple[float, float]:
    """Maximum likelihood (shape xi, scale sigma) of a generalised Pareto distribution for excesses > 0."""
    xi, _, sigma = st.genpareto.fit(excess, 0.1, floc=0, scale=max(np.mean(excess), 1e-6))
    return float(xi), float(sigma)


def bootstrap_gpd(excess: np.ndarray, cluster: np.ndarray, B: int = 200, seed: int = 42) -> np.ndarray:
    """(B, 2) parameters, resampling whole clusters because excesses inside a cluster are dependent."""
    rng, ids = np.random.default_rng(seed), np.unique(cluster)
    members = [excess[cluster == i] for i in ids]
    return np.array([fit_gpd(np.concatenate([members[j] for j in rng.integers(0, len(ids), len(ids))])) for _ in range(B)])


def mean_residual_life(x: np.ndarray, thresholds) -> np.ndarray:
    """(threshold, mean excess, standard error, n) - close to a straight line where a Pareto tail holds."""
    out = []
    for u in thresholds:
        e = x[x > u] - u
        out.append((u, e.mean(), e.std(ddof=1) / np.sqrt(len(e)), len(e)))
    return np.array(out)


def decluster(x: np.ndarray, u: float, run: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs method: a cluster ends after `run` values below u. Returns (index of each exceedance, its cluster, cluster maxima)."""
    at = np.flatnonzero(x > u)
    c = np.r_[0, np.cumsum(np.diff(at) > run)]
    return at, c, np.array([x[at[c == i]].max() for i in range(c[-1] + 1)])


def extremal_index_intervals(x: np.ndarray, u: float) -> float:
    """Ferro and Segers (2003) intervals estimator: about 1 / mean cluster size, 1 = no clustering."""
    t = np.diff(np.flatnonzero(x > u)).astype(float)
    if t.max() <= 2:
        return float(min(1, 2 * t.sum() ** 2 / (len(t) * (t ** 2).sum())))
    return float(min(1, 2 * (t - 1).sum() ** 2 / (len(t) * ((t - 1) * (t - 2)).sum())))


def return_level(u, xi, sigma, rate_per_year, years):
    """Level exceeded by a cluster maximum once in `years` years on average."""
    m = rate_per_year * np.asarray(years, float)
    return u + (sigma * np.log(m) if abs(xi) < 1e-6 else sigma / xi * (m ** xi - 1))


class ResidualTail:
    """Distribution of standardised forecast residuals: empirical body, tails by `tail` = 'empirical', 'gpd' or 'normal'."""

    def __init__(self, z: np.ndarray, tail: str = "gpd", level: float = 0.95):
        self.z, self.tail, self.level = np.sort(z), tail, level
        self.mean, self.sd = z.mean(), z.std()
        if tail == "gpd":
            self.hi, self.lo = np.quantile(z, level), np.quantile(z, 1 - level)
            self.g_hi, self.g_lo = fit_gpd(z[z > self.hi] - self.hi), fit_gpd(self.lo - z[z < self.lo])

    def sf(self, v: np.ndarray) -> np.ndarray:
        """P(Z > v)."""
        v = np.asarray(v, float)
        if self.tail == "normal":
            return st.norm.sf(v, self.mean, self.sd)
        n = len(self.z)
        s = (n - np.searchsorted(self.z, v, side="right") + 0.5) / (n + 1)
        if self.tail == "gpd":
            p, (xh, sh), (xl, sl) = 1 - self.level, self.g_hi, self.g_lo
            s = np.where(v > self.hi, p * st.genpareto.sf(v - self.hi, xh, 0, sh), s)
            s = np.where(v < self.lo, 1 - p * st.genpareto.sf(self.lo - v, xl, 0, sl), s)
        return np.clip(s, 0, 1)

    def upper_quantile(self, a: float) -> float:
        if self.tail == "normal":
            return float(st.norm.ppf(a, self.mean, self.sd))
        if self.tail == "gpd" and a > self.level:
            xi, s = self.g_hi
            return float(self.hi + st.genpareto.ppf(1 - (1 - a) / (1 - self.level), xi, 0, s))
        return float(np.quantile(self.z, a))


def conditional_sf(price, point, scale, levels, days, first, last, train_from, tail="gpd"):
    """P(price > level) for every hour, from residuals of the point forecast seen before the month being forecast.

    levels: one per day. Returns (probability (days, 24), list of (first day, fitted tail))."""
    z = (price - point) / scale
    out, fits, a0 = np.full(price.shape, np.nan), [], int(np.searchsorted(days, np.datetime64(train_from)))
    for a, b in month_starts(days, first, last):
        past = z[a0:a].ravel()
        d = ResidualTail(past[np.isfinite(past)], tail)
        fits.append((a, d))
        out[a:b] = d.sf((np.asarray(levels)[a:b, None] - point[a:b]) / scale[a:b])
    return out, fits
