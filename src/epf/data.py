"""Load the epftoolbox benchmark datasets and reshape them into day x hour matrices.

Dataset: Lago et al. (2021), open-access benchmark for day-ahead electricity prices.
https://zenodo.org/records/4624805  (the same files epftoolbox downloads)

EPEX-DE: 09.01.2012 - 31.12.2017, hourly, CET.
    price    day-ahead price (EUR/MWh)
    load_fc  day-ahead load forecast, TSO Amprion zone (MW)
    res_fc   day-ahead wind + solar generation forecast, 3 largest TSOs (MW)
Both covariates are day-ahead FORECASTS, available before the auction: safe to use for day D.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config

ZENODO_URL = "https://zenodo.org/records/4624805/files/{market}.csv"

COLUMNS = {
    "DE": ["price", "load_fc", "res_fc"],
    "DE_RECENT": ["price", "load_fc", "res_fc"],
    "FR": ["price", "load_fc", "gen_fc"],
    "BE": ["price", "load_fc_fr", "gen_fc_fr"],
    "NP": ["price", "load_fc", "wind_fc"],
    "PJM": ["price", "load_fc", "zonal_load_fc"],
    "DE_SYNTH": ["price", "load_fc", "res_fc"],   # fake data for smoke tests only
}


@dataclass
class MarketData:
    """Hourly data stored as (n_days, 24) matrices, one row per delivery day."""

    market: str
    days: pd.DatetimeIndex
    price: np.ndarray
    covariates: dict[str, np.ndarray] = field(default_factory=dict)

    def pos(self, day) -> int:
        """Row index of a day."""
        return int(self.days.get_loc(pd.Timestamp(day)))

    def positions(self, start, end) -> np.ndarray:
        """Row indices of all days in [start, end], inclusive."""
        mask = (self.days >= pd.Timestamp(start)) & (self.days <= pd.Timestamp(end))
        return np.flatnonzero(mask)

    @property
    def covariate_names(self) -> list[str]:
        return list(self.covariates)


def download_market(market: str | None = None, url: str | None = None) -> pd.DataFrame:
    """Read the raw CSV, downloading it once into DATA_DIR. market defaults to config.MARKET (read at call time)."""
    market = market or config.MARKET
    config.ensure_dirs()
    path = config.DATA_DIR / f"{market}.csv"
    if not path.exists() and market == "DE_SYNTH":
        make_synthetic().to_csv(path)
    elif not path.exists() and market == "DE_RECENT":
        from . import smard
        smard.load_de_recent(config.DATA_DIR)
    elif not path.exists():
        url = url or ZENODO_URL.format(market=market)
        print(f"Downloading {url}")
        pd.read_csv(url, index_col=0).to_csv(path)
    raw = pd.read_csv(path, index_col=0)
    raw.index = pd.to_datetime(raw.index)
    if len(raw.columns) != len(COLUMNS[market]):
        raise ValueError(f"Expected {len(COLUMNS[market])} columns, got {list(raw.columns)}")
    raw.columns = COLUMNS[market]
    return raw


def to_market_data(raw: pd.DataFrame, market: str | None = None) -> MarketData:
    """Reshape an hourly frame into day x hour matrices. Requires exactly 24 rows per day."""
    market = market or config.MARKET
    day = raw.index.normalize()
    counts = pd.Series(1, index=raw.index).groupby(day).sum()
    bad = counts[counts != config.HOURS]
    if len(bad):
        raise ValueError(
            f"{len(bad)} days do not have 24 rows (first: {bad.index[0].date()} has {bad.iloc[0]}). "
            "Fix daylight-saving handling before going further."
        )
    days = pd.DatetimeIndex(counts.index)
    n = len(days)
    mats = {c: raw[c].to_numpy(dtype=float).reshape(n, config.HOURS).copy() for c in raw.columns}
    price = mats.pop("price")
    return MarketData(market=market, days=days, price=price, covariates=mats)


def load_market(market: str | None = None) -> MarketData:
    # not `market=config.MARKET`: that default is frozen at import, before use_market() runs
    market = market or config.MARKET
    return to_market_data(download_market(market), market)


def check_data(raw: pd.DataFrame, train_end: str | None = None) -> dict:
    """Data checks from the plan: completeness, negatives, spikes."""
    train_end = train_end or config.TRAIN_END
    day = raw.index.normalize()
    counts = pd.Series(1, index=raw.index).groupby(day).sum()
    price = raw["price"]
    train_price = price[price.index <= pd.Timestamp(train_end) + pd.Timedelta(hours=23)]
    p95 = float(train_price.quantile(0.95))
    by_year = price.groupby(price.index.year)
    return {
        "start": str(raw.index.min()),
        "end": str(raw.index.max()),
        "n_days": int(counts.size),
        "days_without_24_rows": int((counts != config.HOURS).sum()),
        "missing_values": {c: int(raw[c].isna().sum()) for c in raw.columns},
        "negative_hours_per_year": {int(y): int((s < 0).sum()) for y, s in by_year},
        "train_p95_price": round(p95, 2),
        "share_above_train_p95_per_year": {int(y): round(float((s > p95).mean()), 4) for y, s in by_year},
        "price_summary": {k: round(float(v), 2) for k, v in price.describe().items()},
    }


def save_checks(checks: dict) -> None:
    config.ensure_dirs()
    with open(config.TABLE_DIR / "data_checks.json", "w") as f:
        json.dump(checks, f, indent=2)


def make_synthetic(start="2012-01-09", end="2017-12-31", seed=0) -> pd.DataFrame:
    """Fake data in the DE format, for smoke-testing the pipeline without downloading anything.

    Built so that price rises with load and falls with wind/solar (a crude merit order),
    with occasional spikes and negative prices. Never report results on it.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h")
    t = np.arange(len(idx))
    hour, dow, doy = idx.hour.to_numpy(), idx.dayofweek.to_numpy(), idx.dayofyear.to_numpy()
    daily = np.sin((hour - 6) / 24 * 2 * np.pi)
    weekly = np.where(dow >= 5, -0.15, 0.0)
    yearly = 0.1 * np.cos((doy - 15) / 365 * 2 * np.pi)
    load = 9000 * (1 + 0.15 * daily + weekly + yearly) + rng.normal(0, 200, len(t))
    solar = np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None) * (6000 + 4000 * np.sin((doy - 80) / 365 * 2 * np.pi))
    wind = 8000 * np.clip(1 + 0.6 * np.sin(t / 97) + 0.3 * rng.standard_normal(len(t)).cumsum() / 300, 0.05, None)
    res = solar + wind
    residual = load / 9000 * 40000 - res
    price = 15 + 0.0011 * residual + 0.00000003 * np.clip(residual, 0, None) ** 2
    price += rng.normal(0, 3, len(t))
    spikes = rng.random(len(t)) < 0.003
    price[spikes] += rng.uniform(40, 120, spikes.sum())
    return pd.DataFrame({"price": price, "load_fc": load, "res_fc": res}, index=idx)
