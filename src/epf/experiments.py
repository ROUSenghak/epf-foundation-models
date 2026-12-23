"""Signature experiments: merit-order response test and battery value."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .data import MarketData


# ---------------------------------------------------------------- merit order

def merit_order_response(
    predict_fn: Callable[[dict], np.ndarray],
    data: MarketData,
    positions: np.ndarray,
    factors=(0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3),
    covariate: str = "res_fc",
) -> pd.DataFrame:
    """Re-forecast every day with the day-D wind/solar forecast scaled by each factor.

    predict_fn(future_scale) must return point forecasts of shape (n_days, 24).
    Returns one row per (factor, day): mean predicted price, its change vs. factor 1.0,
    and the day's mean load forecast (to split high-load vs. low-load days).
    """
    base = predict_fn({covariate: 1.0}).mean(axis=1)
    load = data.covariates["load_fc"][positions].mean(axis=1)
    res = data.covariates[covariate][positions].mean(axis=1)
    rows = []
    for f in factors:
        pred = base if f == 1.0 else predict_fn({covariate: f}).mean(axis=1)
        rows.append(
            pd.DataFrame(
                {
                    "factor": f,
                    "day": data.days[positions],
                    "pred_mean": pred,
                    "delta": pred - base,
                    "load_mean": load,
                    "res_mean": res,
                }
            )
        )
    out = pd.concat(rows, ignore_index=True)
    out["load_level"] = np.where(out["load_mean"] >= np.median(load), "high load", "low load")
    return out


def empirical_reference(data: MarketData, positions: np.ndarray, factors, covariate: str = "res_fc") -> pd.DataFrame:
    """What the market itself showed: OLS of daily mean price on daily mean wind/solar and load forecasts.

    Fit on the given (training/validation) days. Returns the implied average price change for each
    scaling factor of the wind/solar forecast, holding load fixed.
    """
    y = data.price[positions].mean(axis=1)
    res = data.covariates[covariate][positions].mean(axis=1)
    load = data.covariates["load_fc"][positions].mean(axis=1)
    X = np.column_stack([np.ones_like(res), res, load])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    slope = beta[1]  # EUR/MWh per MW of wind/solar
    return pd.DataFrame({"factor": list(factors), "delta": [slope * (f - 1) * res.mean() for f in factors],
                         "slope_eur_per_gw": slope * 1000})


# ---------------------------------------------------------------- battery

def battery_backtest(
    fc: pd.DataFrame,
    hours_per_cycle: int = 2,
    efficiency: float = 0.9,
) -> pd.DataFrame:
    """Simple 1 MW / 2 MWh battery, one cycle per day, decided from each model's point forecast.

    Charge in the `hours_per_cycle` cheapest predicted hours, discharge in the most expensive ones,
    settle at actual prices. Simplification: charging is not forced to happen before discharging.
    Returns annual revenue per model and the capture rate vs. perfect foresight.
    """

    def daily_revenue(pred: np.ndarray, actual: np.ndarray) -> np.ndarray:
        order = np.argsort(pred, axis=1)
        charge, discharge = order[:, :hours_per_cycle], order[:, -hours_per_cycle:]
        rows = np.arange(len(pred))[:, None]
        return efficiency * actual[rows, discharge].sum(axis=1) - actual[rows, charge].sum(axis=1)

    results = []
    perfect = None
    for model, g in fc.groupby("model"):
        g = g.sort_values(["day", "hour"])
        pred = g["point"].to_numpy().reshape(-1, 24)
        actual = g["actual"].to_numpy().reshape(-1, 24)
        rev = daily_revenue(pred, actual)
        if perfect is None:
            perfect = daily_revenue(actual, actual).sum()
        results.append({"model": model, "revenue_eur": rev.sum(), "days": len(rev)})
    out = pd.DataFrame(results)
    out["perfect_foresight_eur"] = perfect
    out["capture_rate"] = out["revenue_eur"] / perfect
    return out.sort_values("capture_rate", ascending=False).reset_index(drop=True)
