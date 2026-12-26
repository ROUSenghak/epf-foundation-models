"""SMARD API client and CSV loader for the DE_RECENT dataset.

Data sources:
  price  (filter 4169): day-ahead price DE-LU, EUR/MWh — SMARD API, automatic.
  res_fc (filter 5097): day-ahead wind + solar forecast, MW — SMARD API, automatic.
  load_fc: day-ahead forecasted consumption, MW — manual CSV download from smard.de.

All series are converted to local time (Europe/Berlin) and normalized to exactly 24 hours
per day: the extra October hour is averaged, the missing March hour is interpolated.
"""

from __future__ import annotations

import json
import time as _time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

SMARD_BASE = "https://www.smard.de/app/chart_data"
FILTERS = {"price": 4169, "res_fc": 5097}
RESOLUTION = "hour"
TZ = "Europe/Berlin"
START = "2018-10-01"
END = "2025-12-31"


def _index_url(filter_id: int, base: str = SMARD_BASE) -> str:
    return f"{base}/{filter_id}/DE/index_{RESOLUTION}.json"


def _data_url(filter_id: int, timestamp: int, base: str = SMARD_BASE) -> str:
    return f"{base}/{filter_id}/DE/{filter_id}_DE_{RESOLUTION}_{timestamp}.json"


def _fetch_json(url: str, retries: int = 3, delay: float = 0.5) -> dict:
    import urllib.request

    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "epf-research/0.1"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read())
        except Exception:
            if attempt == retries - 1:
                raise
            _time.sleep(delay * (attempt + 1))
    raise RuntimeError("unreachable")


def fetch_series(
    filter_id: int,
    start: str = START,
    end: str = END,
    cache_dir: Path | None = None,
    base_url: str = SMARD_BASE,
) -> pd.Series:
    """Fetch hourly data from the SMARD API. Returns a UTC-indexed float Series."""
    start_ms = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    end_ms = int((pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)).timestamp() * 1000)

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"smard_{filter_id}_{start}_{end}.parquet"
        if cache_path.exists():
            s = pd.read_parquet(cache_path).squeeze()
            s.index = pd.to_datetime(s.index, utc=True)
            print(f"  Cached {filter_id}: {len(s)} rows")
            return s

    idx_data = _fetch_json(_index_url(filter_id, base_url))
    timestamps = sorted(t for t in idx_data["timestamps"] if t < end_ms)
    timestamps = [t for t in timestamps if t + 7 * 86_400_000 >= start_ms]

    rows: list[tuple[pd.Timestamp, float]] = []
    for i, ts in enumerate(timestamps):
        chunk = _fetch_json(_data_url(filter_id, ts, base_url))
        for point in chunk["series"]:
            if point[1] is not None and start_ms <= point[0] < end_ms:
                rows.append((pd.Timestamp(point[0], unit="ms", tz="UTC"), float(point[1])))
        if (i + 1) % 50 == 0 or i == len(timestamps) - 1:
            print(f"  Filter {filter_id}: {i + 1}/{len(timestamps)} weeks")
        _time.sleep(0.15)

    s = pd.Series(dict(rows), dtype=float).sort_index()
    s.index.name = "timestamp"

    if cache_dir is not None:
        s.to_frame("value").to_parquet(cache_path)
    return s


def load_csv_load_forecast(csv_dir: Path) -> pd.Series:
    """Read manually downloaded SMARD load forecast CSVs (German or English format).

    German: semicolon-separated, comma decimal, columns Datum/Anfang.
    English: semicolon-separated, dot decimal, columns Start date/End date.
    """
    files = sorted(csv_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV files in {csv_dir}.\n"
            "Download from smard.de -> Data download -> Electricity consumption -> "
            "Forecasted consumption -> Germany -> resolution hour -> CSV.\n"
            "Up to 2 years per file, covering 1 Oct 2018 - 31 Dec 2025."
        )
    parts: list[pd.Series] = []
    for f in files:
        header = f.read_text(encoding="utf-8-sig").split("\n", 1)[0].lower()
        is_english = "start date" in header

        if is_english:
            df = pd.read_csv(
                f, sep=";", decimal=".", thousands=",",
                encoding="utf-8-sig", na_values=["-"],
            )
            start_col = next(c for c in df.columns if c.lower().startswith("start"))
            val_col = next(
                c for c in df.columns
                if "grid load" in c.lower() or "total" in c.lower()
            )
            ts = pd.to_datetime(df[start_col].str.strip(), format="%b %d, %Y %I:%M %p")  # "Oct 1, 2018 12:00 AM"
        else:
            # read as text: with thousands="." pandas would turn "01.02.2024" into the integer 1022024
            df = pd.read_csv(f, sep=";", dtype=str, encoding="utf-8-sig", na_values=["-"])
            date_col = next(c for c in df.columns if "datum" in c.lower())
            time_col = next((c for c in df.columns if "anfang" in c.lower()), None)   # newer files: "Datum von" holds both
            val_cols = [
                c for c in df.columns
                if c not in {date_col, time_col} and "ende" not in c.lower() and "datum" not in c.lower()
            ]
            val_col = val_cols[0]
            df[val_col] = pd.to_numeric(
                df[val_col].str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
            )
            when = df[date_col].str.strip()
            if time_col is not None:
                when = when + " " + df[time_col].str.strip()
            ts = pd.to_datetime(when, format="%d.%m.%Y %H:%M")

        s = pd.Series(df[val_col].values, index=ts, dtype=float).dropna()
        s.index = s.index.tz_localize(TZ, ambiguous="infer")
        s.index = s.index.tz_convert("UTC")
        parts.append(s)
    combined = pd.concat(parts).sort_index()
    return combined[~combined.index.duplicated(keep="first")]


def to_local_24h(s: pd.Series, start: str = START, end: str = END) -> pd.Series:
    """Convert a UTC-indexed series to Europe/Berlin with exactly 24 rows per day.

    October DST (25-hour day): duplicate hour is averaged.
    March DST (23-hour day): missing hour is linearly interpolated.
    """
    if s.index.tz is None:
        s = s.tz_localize("UTC")
    s = s.tz_convert(TZ).copy()
    s.index = s.index.tz_localize(None)

    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end) + pd.Timedelta(hours=23)
    s = s[(s.index >= start_dt) & (s.index <= end_dt)]

    if s.index.has_duplicates:
        s = s.groupby(s.index).mean()

    date = s.index.normalize()
    counts = s.groupby(date).size()
    short = counts[counts < 24].index
    if len(short):
        # fill every short day from the same `date` mask, then rebuild s once
        filled = [
            s[date == d].reindex(pd.date_range(d, periods=24, freq="h")).interpolate(limit_direction="both")
            for d in short
        ]
        s = pd.concat([s[~date.isin(short)], *filled])

    return s.sort_index()


def load_de_recent(data_dir: Path | None = None) -> pd.DataFrame:
    """Build the DE_RECENT dataset from SMARD API + CSV files. Saves DE_RECENT.csv."""
    data_dir = data_dir or config.DATA_DIR
    out_path = data_dir / "DE_RECENT.csv"

    smard_dir = data_dir / "smard"
    cache_dir = smard_dir / "cache"
    csv_dir = smard_dir / "load_forecast"

    local: dict[str, pd.Series] = {}
    for name, fid in FILTERS.items():
        print(f"Fetching {name} (SMARD filter {fid})...")
        raw = fetch_series(fid, START, END, cache_dir)
        local[name] = to_local_24h(raw)

    print("Loading load_fc from CSVs...")
    raw_load = load_csv_load_forecast(csv_dir)
    local["load_fc"] = to_local_24h(raw_load)

    idx = local["price"].index
    for name in ("load_fc", "res_fc"):
        idx = idx.intersection(local[name].index)
    df = pd.DataFrame({name: local[name].reindex(idx) for name in ["price", "load_fc", "res_fc"]})
    df.index.name = "timestamp"

    n_missing = int(df.isna().sum().sum())
    if n_missing:
        print(f"WARNING: {n_missing} NaN values after alignment, forward-filling")
        df = df.ffill().bfill()

    df.to_csv(out_path)
    print(f"Saved {len(df)} rows ({len(df) // 24} days) -> {out_path}")
    return df
