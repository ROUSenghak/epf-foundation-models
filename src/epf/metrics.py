"""Metrics, regimes and the Diebold-Mariano test, all on the shared long forecast format."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config


def pinball(y: np.ndarray, q_pred: np.ndarray, levels=config.QUANTILES) -> np.ndarray:
    """Mean pinball loss per quantile level. y: (n,), q_pred: (n, Q). Returns (Q,)."""
    levels = np.asarray(levels)
    diff = y[:, None] - q_pred
    return np.mean(np.maximum(levels * diff, (levels - 1) * diff), axis=0)


def crps_from_quantiles(y: np.ndarray, q_pred: np.ndarray) -> float:
    """CRPS approximated as 2 x the average pinball loss over the quantile grid (EUR/MWh)."""
    return float(2 * pinball(y, q_pred).mean())


def score(frame: pd.DataFrame, naive_mae: float | None = None) -> dict:
    """Scores for one model on one slice of rows."""
    y, p = frame["actual"].to_numpy(), frame["point"].to_numpy()
    err = y - p
    out = {
        "n_hours": len(frame),
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
    }
    out["rMAE"] = out["MAE"] / naive_mae if naive_mae else np.nan
    q = frame[config.QCOLS].to_numpy()
    out["CRPS"] = crps_from_quantiles(y, q) if np.isfinite(q).all() else np.nan
    # the 80% interval needs only the outer quantiles
    lo, hi = q[:, 0], q[:, -1]
    out["coverage80"] = float(np.mean((y >= lo) & (y <= hi))) if np.isfinite(lo).all() and np.isfinite(hi).all() else np.nan
    return out


def regime_masks(frame: pd.DataFrame, spike_threshold: float, res_threshold: float | None = None) -> dict[str, pd.Series]:
    """Boolean masks for the regimes in the plan. Thresholds must come from TRAINING data.

    high_res needs a `res_fc` column (the day-ahead wind + solar forecast for that hour).
    """
    day = pd.to_datetime(frame["day"])
    peak = (day.dt.dayofweek < 5) & frame["hour"].between(8, 19)
    masks = {
        "all": pd.Series(True, index=frame.index),
        "spike": frame["actual"] > spike_threshold,
        "negative": frame["actual"] < 0,
        "peak": peak,
        "offpeak": ~peak,
    }
    if res_threshold is not None and "res_fc" in frame:
        masks["high_res"] = frame["res_fc"] > res_threshold
    return masks


def score_table(fc: pd.DataFrame, spike_threshold: float, res_threshold: float | None = None,
                naive_model: str = "naive") -> pd.DataFrame:
    """Scores for every model x regime. rMAE uses the naive model's MAE on the same rows."""
    naive = fc[fc["model"] == naive_model].reset_index(drop=True)
    naive_mae = {}
    if len(naive):
        for regime, m in regime_masks(naive, spike_threshold, res_threshold).items():
            if m.any():
                naive_mae[regime] = float(np.mean(np.abs(naive.loc[m, "actual"] - naive.loc[m, "point"])))
    rows = []
    for model, g in fc.groupby("model"):
        g = g.reset_index(drop=True)
        for regime, m in regime_masks(g, spike_threshold, res_threshold).items():
            if m.any():
                rows.append({"model": model, "regime": regime, **score(g[m], naive_mae.get(regime))})
    return pd.DataFrame(rows)


def dm_test(fc: pd.DataFrame, model_a: str, model_b: str) -> float:
    """One-sided multivariate Diebold-Mariano test (Lago et al., 2021, L1 norm over the 24 hours).

    H0: model_b is not more accurate than model_a. A small p-value means model_b is
    significantly better than model_a.
    """
    a = fc[fc["model"] == model_a].sort_values(["day", "hour"])
    b = fc[fc["model"] == model_b].sort_values(["day", "hour"])
    if len(a) != len(b) or not (a["day"].to_numpy() == b["day"].to_numpy()).all():
        raise ValueError(f"{model_a} and {model_b} do not cover the same days")
    ea = np.abs(a["actual"].to_numpy() - a["point"].to_numpy()).reshape(-1, config.HOURS).sum(axis=1)
    eb = np.abs(b["actual"].to_numpy() - b["point"].to_numpy()).reshape(-1, config.HOURS).sum(axis=1)
    d = ea - eb
    if np.std(d, ddof=1) == 0:
        return 0.5
    dm = d.mean() / (np.std(d, ddof=1) / np.sqrt(len(d)))
    return float(1 - stats.norm.cdf(dm))


def dm_matrix(fc: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """p-values: cell (row a, column b) small => column model b beats row model a."""
    out = pd.DataFrame(np.nan, index=models, columns=models)
    for a in models:
        for b in models:
            if a != b:
                out.loc[a, b] = dm_test(fc, a, b)
    return out
