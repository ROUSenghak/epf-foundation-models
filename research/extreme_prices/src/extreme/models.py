"""Classifiers and the walk-forward loop: re-fitted at the start of every month on past days only."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler

from .paths import SEED

warnings.filterwarnings("ignore", message=".*valid feature names.*")
warnings.filterwarnings("ignore", message=".*was deprecated in version 1.10.*")


def clip8(x):
    """Keep standardised inputs in [-8, 8] so a single extreme input cannot dominate the linear models."""
    return np.clip(x, -8, 8)


def make(kind: str, **kw):
    """`balanced=True` weights the classes; every other keyword goes to the estimator."""
    cw = "balanced" if kw.pop("balanced", False) else None
    if kind in ("logit_l2", "logit_l1"):
        est = LogisticRegression(C=kw.pop("C", 0.1), l1_ratio=1.0 if kind.endswith("l1") else 0.0, solver="liblinear" if kind.endswith("l1") else "lbfgs",
                                 class_weight=cw, max_iter=1000, random_state=SEED)
        return make_pipeline(SimpleImputer(strategy="median"), RobustScaler(quantile_range=(5, 95)), FunctionTransformer(clip8), est)
    if kind == "rf":
        d = dict(n_estimators=200, min_samples_leaf=10, max_features="sqrt", max_samples=0.5)
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestClassifier(**{**d, **kw}, class_weight=cw, n_jobs=3, random_state=SEED))
    if kind == "lgbm":
        from lightgbm import LGBMClassifier
        d = dict(n_estimators=200, learning_rate=0.03, num_leaves=7, min_child_samples=50, subsample=0.7, subsample_freq=1,
                 colsample_bytree=0.5, reg_lambda=10.0)
        return LGBMClassifier(**{**d, **kw}, class_weight=cw, n_jobs=3, random_state=SEED, verbose=-1, deterministic=True, force_row_wise=True)
    raise ValueError(kind)


def month_starts(days: pd.DatetimeIndex, first: str, last: str) -> list[tuple[int, int]]:
    """[start, stop) day positions of every calendar month between first and last."""
    pos = np.flatnonzero((days >= first) & (days <= last))
    key = days[pos].year * 12 + days[pos].month
    return [(int(g[0]), int(g[-1]) + 1) for g in np.split(pos, np.flatnonzero(np.diff(key)) + 1)]


def walk_forward(x: pd.DataFrame, y: np.ndarray, days: pd.DatetimeIndex, first: str, last: str, train_from: str,
                 kind: str = "lgbm", window_days: int | None = None, min_events: int = 20, **kw) -> np.ndarray:
    """P(event) for every hour of first..last, (days, 24), NaN elsewhere. Training days are strictly before the month forecast.

    With fewer than `min_events` past events the forecast is the past event frequency, not a fitted model.
    """
    X, Y = x.to_numpy(np.float32), y.ravel()
    out = np.full(len(Y), np.nan)
    begin = int(np.searchsorted(days, pd.Timestamp(train_from)))
    for a, b in month_starts(days, first, last):
        lo = begin if window_days is None else max(begin, a - window_days)
        tr = np.arange(24 * lo, 24 * a)
        tr = tr[~np.isnan(Y[tr])]
        te = np.arange(24 * a, 24 * b)
        if Y[tr].sum() < min_events:
            out[te] = Y[tr].mean() if len(tr) else 0.0
            continue
        out[te] = make(kind, **kw).fit(X[tr], Y[tr].astype(int)).predict_proba(X[te])[:, 1]
    return out.reshape(-1, 24)


def recalibrate(p: np.ndarray, y: np.ndarray, days, first: str, last: str, min_events: int = 20) -> np.ndarray:
    """Platt scaling learned each month on the earlier out-of-sample probabilities of the same model. NaN before `first`."""
    out, z = np.where((days >= pd.Timestamp(first))[:, None], p, np.nan), np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    for a, b in month_starts(days, first, last):
        past = np.isfinite(z[:a]) & np.isfinite(y[:a])
        if y[:a][past].sum() < min_events:
            continue
        m = LogisticRegression(C=1e3).fit(z[:a][past][:, None], y[:a][past].astype(int))
        out[a:b] = m.predict_proba(z[a:b].reshape(-1, 1))[:, 1].reshape(-1, 24)
    return out


def isotonic_probability(score: np.ndarray, y: np.ndarray, days, first: str, last: str, train_from: str) -> np.ndarray:
    """Turns any score into a probability with a monotone step function learned each month on past days.

    For a yes/no event this is isotonic distributional regression on one input: no tuning, and the ranking stays the same apart from ties.
    """
    from sklearn.isotonic import IsotonicRegression
    out, begin = np.full(score.shape, np.nan), int(np.searchsorted(days, pd.Timestamp(train_from)))
    for a, b in month_starts(days, first, last):
        s, t = score[begin:a].ravel(), y[begin:a].ravel()
        ok = np.isfinite(s) & np.isfinite(t)
        n = ok.sum()
        p = IsotonicRegression(out_of_bounds="clip").fit(s[ok], t[ok]).predict(score[a:b].ravel())
        out[a:b] = np.clip(p, 0.5 / (n + 1), 1 - 0.5 / (n + 1)).reshape(-1, 24)      # never exactly 0 or 1
    return out
