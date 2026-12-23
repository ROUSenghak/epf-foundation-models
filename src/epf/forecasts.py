"""One shared forecast format for every model, so metrics and plots never care who made a forecast.

Long format, one row per (day, hour):
    day, hour, model, point, q0.1 ... q0.9, actual
`point` is the median for probabilistic models. Point-only models leave the quantile columns empty.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data import MarketData


def make_frame(
    data: MarketData,
    positions: np.ndarray,
    point: np.ndarray,
    model: str,
    quantiles: np.ndarray | None = None,
) -> pd.DataFrame:
    """point: (n, 24). quantiles: (n, 24, len(QUANTILES)) or None."""
    n = len(positions)
    if point.shape != (n, config.HOURS):
        raise ValueError(f"point has shape {point.shape}, expected {(n, config.HOURS)}")
    frame = pd.DataFrame(
        {
            "day": np.repeat(data.days[positions].to_numpy(), config.HOURS),
            "hour": np.tile(np.arange(config.HOURS), n),
            "model": model,
            "point": point.ravel(),
        }
    )
    if quantiles is not None:
        q = np.sort(quantiles, axis=-1)  # guard against quantile crossing
        for j, col in enumerate(config.QCOLS):
            frame[col] = q[..., j].ravel()
    else:
        for col in config.QCOLS:
            frame[col] = np.nan
    frame["actual"] = data.price[positions].ravel()
    return frame


def save(frame: pd.DataFrame, name: str | None = None) -> None:
    config.ensure_dirs()
    name = name or frame["model"].iloc[0]
    frame.to_parquet(config.FORECAST_DIR / f"{name}.parquet", index=False)
    print(f"Saved {len(frame)} rows -> {config.FORECAST_DIR / f'{name}.parquet'}")


def load_all(pattern: str = "*.parquet") -> pd.DataFrame:
    files = sorted(config.FORECAST_DIR.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No forecasts in {config.FORECAST_DIR}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
