"""Hourly features for day D, built only from what is known when day D is forecast.

Groups (names used in the ablations):
  A  past prices and calendar          B  demand and wind + solar forecasts
  C  point forecasts of the base models    D  their predictive uncertainty and recent errors
  E  disagreement between base models

Settings:
  B  retrospective: the wind + solar forecast of day D is used, although it is published after the auction
  A  strict: that forecast enters only up to D-1, and so do the base forecasts (models chronos_A, lear_A)
  W  strict + weather: as A, plus wind + solar predicted from archived weather forecasts issued before the auction

Prices are rescaled per day so the classifier sees the same scale in cheap and expensive years: with m = median and
u = threshold, both from the past 90 days, x -> (x - m) / (u - m). For events with a fixed threshold, EUR/MWh / 100.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import dst_days

TAIL_LEVELS = [0.01, *[round(0.05 * k, 2) for k in range(1, 20)], 0.99]      # the native quantiles of Chronos-2
LO, MID, HI = 0, 4, 8        # positions of the 10%, 50% and 90% quantiles


def easter(year: int) -> pd.Timestamp:
    a, b, c = year % 19, year // 100, year % 100
    h = (19 * a + b - b // 4 - (b - (b + 8) // 25 + 1) // 3 + 15) % 30
    k = (32 + 2 * (b % 4) + 2 * (c // 4) - h - c % 4) % 7
    m = (a + 11 * h + 22 * k) // 451
    month, day = divmod(h + k - 7 * m + 114, 31)
    return pd.Timestamp(year, month, day + 1)


def german_holidays(days: pd.DatetimeIndex) -> np.ndarray:
    """Holidays common to all German states."""
    out = set()
    for y in sorted(set(days.year)):
        e = easter(y)
        out |= {pd.Timestamp(y, 1, 1), pd.Timestamp(y, 5, 1), pd.Timestamp(y, 10, 3), pd.Timestamp(y, 12, 25), pd.Timestamp(y, 12, 26)}
        out |= {e + pd.Timedelta(days=k) for k in (-2, 1, 39, 50)}
    return days.isin(out)


def lag(x: np.ndarray, k: int) -> np.ndarray:
    """Row d of the result is row d-k of x (NaN for the first k days)."""
    out = np.full(x.shape, np.nan)
    out[k:] = x[:-k]
    return out


def trailing(daily: np.ndarray, w: int, how: str = "mean") -> np.ndarray:
    """Statistic of days d-w .. d-1 for each day d: never includes day d."""
    s = pd.Series(daily).rolling(w, min_periods=max(3, w // 2))
    return getattr(s, how)().shift(1).to_numpy()


def relative_scale(price: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(m, s) per day: m = median of the 90 previous days, s = u - m. (x - m) / s is 0 at the usual price and 1 at the limit."""
    m = np.array([np.median(price[d - 90:d]) if d >= 90 else np.nan for d in range(len(price))])
    return m, np.maximum(u - m, 1.0)


def past_rank(x: np.ndarray, w: int = 90) -> np.ndarray:
    """Share of the hourly values of the previous w days that lie below x[d, h]."""
    out = np.full(x.shape, np.nan)
    for d in range(w, len(x)):
        out[d] = np.searchsorted(np.sort(x[d - w:d], axis=None), x[d]) / (24 * w)
    return out


@dataclass
class Table:
    """Long table, one row per hour, aligned with price.ravel(). `groups` maps a group to its columns."""
    x: pd.DataFrame
    groups: dict[str, list[str]] = field(default_factory=dict)

    def cols(self, groups: str) -> list[str]:
        return [c for g in groups for c in self.groups.get(g, [])]


def build(md, u, label, base: dict[str, tuple], setting: str = "B", scale: str = "relative", res_proxy=None, tails=None) -> Table:
    """u: threshold per day; label: (days, 24) event indicator, used only through past days; base: model -> (point, quantiles);
    tails: model -> the 21 quantiles of TAIL_LEVELS."""
    P, n = md.price, len(md.days)
    load, res = md.covariates["load_fc"], md.covariates["res_fc"]
    f, groups = {}, {}

    def put(group, name, v):
        v = np.asarray(v, dtype=float)
        f[name] = (np.repeat(v[:, None], 24, axis=1) if v.ndim == 1 else v).ravel().astype(np.float32)
        groups.setdefault(group, []).append(name)

    if scale == "relative":
        m, s = relative_scale(P, u)
    else:
        m, s = np.zeros(n), np.full(n, 100.0)
    z = lambda v: (v - (m if v.ndim == 1 else m[:, None])) / (s if v.ndim == 1 else s[:, None])
    w = lambda v: v / (s if v.ndim == 1 else s[:, None])                       # for differences and widths

    # ---- A: past prices and calendar
    for k in (1, 2, 7):
        put("A", f"price_lag{k}", z(lag(P, k)))
    put("A", "price_same_hour_7d", z(np.nanmean([lag(P, k) for k in range(1, 8)], axis=0) if n > 7 else lag(P, 1)))
    last = lag(P, 1)
    put("A", "price_d1_max", z(last.max(1)))
    put("A", "price_d1_min", z(last.min(1)))
    put("A", "price_d1_last", z(last[:, 23]))
    put("A", "price_ramp_d1", w(last - np.c_[last[:, :1], last[:, :-1]]))
    for k in (7, 28):
        put("A", f"price_mean_{k}d", z(trailing(P.mean(1), k)))
        put("A", f"price_vol_{k}d", w(trailing(P.std(1), k)))
    put("A", "u_level", (u if scale == "relative" else trailing(P.mean(1), 90)) / 100)
    ev = np.nan_to_num(label).max(1)
    for k in (7, 30):
        put("A", f"event_days_{k}d", trailing(ev, k, "sum"))
    since, c = np.empty(n), 60.0
    for d in range(n):                                   # days since the last event day, seen from day d
        since[d] = c
        c = 1.0 if ev[d] else min(c + 1, 60.0)
    put("A", "days_since_event", since)
    hours, dow, doy = np.arange(24), md.days.dayofweek.to_numpy(), md.days.dayofyear.to_numpy()
    for k in (1, 2):
        put("A", f"hour_sin{k}", np.tile(np.sin(2 * np.pi * k * hours / 24), (n, 1)))
        put("A", f"hour_cos{k}", np.tile(np.cos(2 * np.pi * k * hours / 24), (n, 1)))
    put("A", "year_sin", np.sin(2 * np.pi * doy / 365.25))
    put("A", "year_cos", np.cos(2 * np.pi * doy / 365.25))
    put("A", "saturday", dow == 5)
    put("A", "sunday_or_holiday", (dow == 6) | german_holidays(md.days))

    # ---- B: fundamentals, in GW
    if setting == "B":
        ren, tag = res, "D"
    elif setting == "A":
        ren, tag = lag(res, 1), "D-1"
    elif setting == "W":
        ren, tag = res_proxy, "D, from weather"
    else:
        raise ValueError(setting)
    resid = (load - ren) / 1000
    put("B", "load", load / 1000)
    put("B", "renewables", ren / 1000)
    put("B", "residual_load", resid)
    put("B", "renewable_share", ren / load)
    put("B", "residual_rank_90d", past_rank(np.nan_to_num(resid, nan=np.nanmedian(resid[:100]))))
    put("B", "residual_day_max", resid.max(1))
    put("B", "residual_day_min", resid.min(1))
    put("B", "residual_ramp1", resid - np.c_[resid[:, :1], resid[:, :-1]])
    put("B", "residual_ramp3", resid - np.c_[np.repeat(resid[:, :1], 3, 1), resid[:, :-3]])
    put("B", "residual_change_d1", resid - lag((load - res) / 1000, 1))
    put("B", "load_change_d7", (load - lag(load, 7)) / 1000)

    # ---- C, D: base forecasts and their uncertainty
    limit = u[:, None]
    for name, (p, q) in base.items():
        put("C", f"{name}_margin", w(p - limit) if scale == "relative" else p / 100)
        put("C", f"{name}_day_max", z(p.max(1)))
        put("C", f"{name}_day_min", z(p.min(1)))
        err = P - p
        put("D", f"{name}_mae_7d", w(trailing(np.abs(err).mean(1), 7)))
        put("D", f"{name}_bias_7d", w(trailing(err.mean(1), 7)))
        if q is not None:
            put("D", f"{name}_width", w(q[..., HI] - q[..., LO]))
            put("D", f"{name}_up", w(q[..., HI] - q[..., MID]))
            put("D", f"{name}_asym", (q[..., HI] + q[..., LO] - 2 * q[..., MID]) / np.maximum(q[..., HI] - q[..., LO], 0.1))
            put("D", f"{name}_exceed", np.clip(exceed_score(q, u), -20, 20))
            hit = ((P >= q[..., LO]) & (P <= q[..., HI])).astype(float)
            hit[np.isnan(q[..., LO])] = np.nan
            put("D", f"{name}_cover_30d", trailing(hit.mean(1), 30))

    for name, q in (tails or {}).items():
        put("D", f"{name}_p_above", exceed_probability(q, u))
        put("D", f"{name}_q99_margin", w(q[..., -1] - limit))
        put("D", f"{name}_q01_margin", w(q[..., 0] - limit))
        put("D", f"{name}_tail_ratio", (q[..., -1] - q[..., 10]) / np.maximum(q[..., 18] - q[..., 10], 0.5))

    # ---- E: disagreement
    names = list(base)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = base[a][0] - base[b][0]
            put("E", f"diff_{a}_{b}", w(d))
            put("E", f"absdiff_{a}_{b}", w(np.abs(d)))
            put("E", f"absdiff_day_{a}_{b}", w(np.abs(d).mean(1)))
    if len(names) > 2:
        put("E", "spread_all", w(np.std([base[k][0] for k in names], axis=0)))
    return Table(pd.DataFrame(f), groups)


def exceed_score(q: np.ndarray, u) -> np.ndarray:
    """Where the threshold sits in the forecast distribution: -(u - q50) / (q90 - q50). 0 = at the median, -1 = at the 90% quantile.

    Higher means more likely to exceed. No fitting, no parameters.
    """
    u = np.broadcast_to(np.asarray(u, float), (len(q),))[:, None]
    up, down = np.maximum(q[..., HI] - q[..., MID], 0.5), np.maximum(q[..., MID] - q[..., LO], 0.5)
    d = q[..., MID] - u
    return np.where(d < 0, d / up, d / down)


def exceed_probability(q: np.ndarray, u) -> np.ndarray:
    """P(price > u) read from the 21 quantiles: linear between them, exponential beyond 1% and 99%."""
    lev = np.array(TAIL_LEVELS)
    u = np.broadcast_to(np.asarray(u, float), (len(q),))[:, None]
    k = (q <= u[..., None]).sum(-1)                                        # quantiles at or below the limit
    i = np.clip(k, 1, len(lev) - 1)
    a, b = np.take_along_axis(q, (i - 1)[..., None], -1)[..., 0], np.take_along_axis(q, i[..., None], -1)[..., 0]
    cdf = lev[i - 1] + (lev[i] - lev[i - 1]) * np.clip((u - a) / np.maximum(b - a, 1e-6), 0, 1)
    up, down = np.maximum(q[..., -1] - q[..., -2], 0.5) / np.log(5), np.maximum(q[..., 1] - q[..., 0], 0.5) / np.log(5)
    out = np.where(k == len(lev), 0.01 * np.exp(-np.maximum(u - q[..., -1], 0) / up), 1 - cdf)
    out = np.where(k == 0, 1 - 0.01 * np.exp(-np.maximum(q[..., 0] - u, 0) / down), out)
    return np.where(np.isfinite(q[..., 0]) & np.isfinite(u), out, np.nan)


def dst_mask(days) -> np.ndarray:
    return dst_days(days) != 0
