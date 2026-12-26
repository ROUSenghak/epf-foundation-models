"""Baselines: similar-day naive and LEAR.

LEAR follows Lago et al. (2021): 24 LASSO regressions (one per hour), re-fitted on a rolling
calibration window, with variance-stabilised inputs. This is a compact re-implementation of the
epftoolbox model (single calibration window, no ensemble), written here to avoid installing
epftoolbox and its TensorFlow dependency.
"""

from __future__ import annotations

import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LassoLarsIC

from .data import MarketData

PRICE_LAGS = (1, 2, 3, 7)      # days
COVARIATE_LAGS = (0, 1, 7)     # 0 = the forecast for day D itself (wind + solar: published ~18:00 on D-1)


def naive_forecast(data: MarketData, positions: np.ndarray) -> np.ndarray:
    """Similar-day rule: Monday, Saturday, Sunday copy the same day last week; other days copy yesterday."""
    if positions.min() < 7:
        raise ValueError("Naive forecast needs 7 days of history")
    dow = data.days[positions].dayofweek.to_numpy()
    lag = np.where(np.isin(dow, (0, 5, 6)), 7, 1)
    return data.price[positions - lag]


class MedianAsinhScaler:
    """Median/MAD normalisation followed by asinh (Uniejewski et al., 2018). Robust to spikes and negatives."""

    def fit(self, x: np.ndarray) -> "MedianAsinhScaler":
        self.median = np.median(x, axis=0)
        mad = 1.4826 * np.median(np.abs(x - self.median), axis=0)
        self.mad = np.where(mad > 1e-9, mad, 1.0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return np.arcsinh((x - self.median) / self.mad)

    def inverse_transform(self, z: np.ndarray) -> np.ndarray:
        return np.sinh(z) * self.mad + self.median


def lear_features(data: MarketData, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (continuous features, weekday dummies) for target days at `positions`.

    Continuous: prices of D-1, D-2, D-3, D-7 (24 each) and each covariate for D, D-1, D-7 (24 each).
    For DE this gives 96 + 144 = 240 continuous features, plus 7 weekday dummies.
    """
    if positions.min() < max(PRICE_LAGS):
        raise ValueError("LEAR needs 7 days of history before the first target day")
    parts = [data.price[positions - k] for k in PRICE_LAGS]
    for mat in data.covariates.values():
        parts += [mat[positions - k] for k in COVARIATE_LAGS]
    dummies = np.eye(7)[data.days[positions].dayofweek.to_numpy()]
    return np.hstack(parts), dummies


def _fit_predict_hour(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        alpha = LassoLarsIC(criterion="aic", max_iter=2500).fit(x_train, y_train).alpha_
        model = Lasso(alpha=max(alpha, 1e-6), max_iter=2500).fit(x_train, y_train)
    return model.predict(x_test)


def lear_forecast(
    data: MarketData,
    positions: np.ndarray,
    calibration_days: int = 728,
    recalibrate_every: int = 1,
    n_jobs: int = -1,
    verbose: bool = True,
) -> np.ndarray:
    """Rolling LEAR forecasts for the days at `positions` (sorted). Returns (n, 24).

    recalibrate_every=1 re-fits every day (the standard setup). Use 7 for a ~7x faster run.
    The calibration window always ends the day before the first day of each block: no look-ahead.
    """
    positions = np.asarray(positions)
    preds = np.empty((len(positions), 24))
    n_blocks = int(np.ceil(len(positions) / recalibrate_every))
    with Parallel(n_jobs=n_jobs) as parallel:
        for b in range(n_blocks):
            sl = slice(b * recalibrate_every, (b + 1) * recalibrate_every)
            block = positions[sl]
            t0 = block[0]
            train_pos = np.arange(max(7, t0 - calibration_days), t0)
            x_cal, d_cal = lear_features(data, train_pos)
            x_blk, d_blk = lear_features(data, block)
            sx = MedianAsinhScaler().fit(x_cal)
            sy = MedianAsinhScaler().fit(data.price[train_pos])
            x_train = np.hstack([sx.transform(x_cal), d_cal])
            x_test = np.hstack([sx.transform(x_blk), d_blk])
            y_train = sy.transform(data.price[train_pos])
            cols = parallel(delayed(_fit_predict_hour)(x_train, y_train[:, h], x_test) for h in range(24))
            preds[sl] = sy.inverse_transform(np.column_stack(cols))
            if verbose and (b % 20 == 0 or b == n_blocks - 1):
                print(f"  LEAR block {b + 1}/{n_blocks} ({data.days[t0].date()})")
    return preds
