"""Load prices, inputs and saved forecasts as (day, hour) matrices."""
from __future__ import annotations

import numpy as np
import pandas as pd

from epf import config
from epf.data import MarketData, to_market_data

from .paths import OLD, PRED, PRICE_CSV


def load_market() -> MarketData:
    raw = pd.read_csv(PRICE_CSV, index_col=0, parse_dates=True)
    raw.columns = ["price", "load_fc", "res_fc"]
    return to_market_data(raw, "DE_RECENT")


def dst_days(days: pd.DatetimeIndex) -> np.ndarray:
    """+1 for the 25-hour October day, -1 for the 23-hour March day, 0 otherwise."""
    start = pd.DatetimeIndex(days).tz_localize("Europe/Berlin")
    end = (pd.DatetimeIndex(days) + pd.Timedelta(days=1)).tz_localize("Europe/Berlin")
    return ((end - start) / pd.Timedelta(hours=1)).to_numpy().round().astype(int) - 24


def strict_market(md: MarketData) -> MarketData:
    """Setting A: the wind + solar forecast is moved back one day, so 'day D' holds the value published for D-1.

    The first day has no predecessor and keeps its own value; it is never a target day.
    """
    res = md.covariates["res_fc"]
    return MarketData(md.market, md.days, md.price,
                      {"load_fc": md.covariates["load_fc"], "res_fc_lag1": np.vstack([res[:1], res[:-1]])})


FILES = {   # model -> files that together cover the longest possible period
    "naive": ["second_year/naive_2024", "forecasts/naive", "second_year/naive_2026"],
    "dnn": ["second_year/dnn_2024", "second_year/dnn_2025", "second_year/dnn_2026"],
    "tabpfn": ["second_year/tabpfn2_2024", "second_year/tabpfn2_2025", "second_year/tabpfn2_2026"],
    "chronos": ["second_year/chronos2_zs_covariates_2024", "forecasts/chronos2_zs_covariates",
                "second_year/chronos2_zs_covariates_2026"],
    "lear": ["second_year/lear_4windows_2024", "second_year/lear_4windows_2025", "second_year/lear_4windows_2026"],
}
NEW = {"chronos": ["chronos_B"], "lear": ["lear_B"], "chronos_A": ["chronos_A"], "lear_A": ["lear_A"],
       "chronos_W": ["chronos_W"], "lear_W": ["lear_W"]}


def load_forecast(name: str, md: MarketData) -> tuple[np.ndarray, np.ndarray | None]:
    """(point (n, 24), quantiles (n, 24, 9) or None) on the calendar of `md`; NaN where no forecast exists."""
    n = len(md.days)
    point, q = np.full((n, 24), np.nan), np.full((n, 24, len(config.QUANTILES)), np.nan)
    paths = [OLD / f"{f}.parquet" for f in FILES.get(name, [])] + [PRED / f"{f}.parquet" for f in NEW.get(name, [])]
    paths = [p for p in paths if p.exists()]
    if not paths:
        raise FileNotFoundError(name)
    for path in paths:
        f = pd.read_parquet(path).sort_values(["day", "hour"])
        idx = md.days.get_indexer(pd.DatetimeIndex(f["day"].unique()))
        if len(f) != 24 * len(idx) or (idx < 0).any():
            raise ValueError(f"{path.name}: incomplete days")
        if not np.allclose(f["actual"].to_numpy(), md.price[idx].ravel()):
            raise ValueError(f"{path.name}: prices differ from the dataset")
        point[idx] = f["point"].to_numpy().reshape(-1, 24)
        q[idx] = f[config.QCOLS].to_numpy(dtype=float).reshape(-1, 24, len(config.QUANTILES))
    return point, (q if np.isfinite(q).any() else None)
