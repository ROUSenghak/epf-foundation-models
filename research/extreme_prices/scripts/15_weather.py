"""Setting W: a wind + solar forecast that could really have been made before the auction.

Archived weather forecasts (Open-Meteo Previous Runs API, CC BY 4.0) with the suffix _previous_day2: each value comes from a run started at
least 48 hours before the hour it describes, so it was public before noon on D-1. Each month a ridge regression learns, on past
days only, how these weather forecasts translate into the wind + solar forecast that SMARD publishes later.

    python 15_weather.py download      # about 30 small requests, kept in data/weather/
    python 15_weather.py proxy         # results/predictions/res_proxy.npy
    python 15_weather.py chronos       # Chronos-2 with that proxy as its forecast for day D
"""
import json
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

from extreme.data import load_market as market                  # not extreme.setup: LightGBM loaded before PyTorch crashes on macOS
from extreme.paths import PRED, REPO

RAW = REPO / "data" / "weather"
POINTS = [(54.3, 7.5), (54.6, 13.5), (54.3, 9.2), (53.2, 8.0), (52.6, 10.2), (53.7, 12.3), (52.2, 13.8), (51.5, 7.5), (51.8, 11.7), (50.6, 9.2), (49.6, 11.3),
          (48.3, 11.8), (48.6, 9.3), (49.8, 7.3)]
VARS = ["wind_speed_100m", "shortwave_radiation", "temperature_2m"]
MODELS = ["icon_global", "gfs_global"]
FIRST = "2024-02-20"                      # first day on which every variable exists


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    quarters = pd.date_range("2024-01-01", "2026-12-26", freq="QS")
    for m in MODELS:
        for a in quarters:
            out, end = RAW / f"{m}_{a:%Y-%m}.json", min(a + pd.offsets.QuarterEnd(0), pd.Timestamp("2026-12-27"))
            if out.exists():
                continue
            url = ("https://previous-runs-api.open-meteo.com/v1/forecast?latitude=" + ",".join(str(p[0]) for p in POINTS) + "&longitude=" + ",".join(str(p[1]) for p in POINTS)
                   + f"&start_date={max(a, pd.Timestamp('2024-02-18')):%Y-%m-%d}&end_date={end:%Y-%m-%d}&models={m}&timezone=GMT&hourly=" + ",".join(f"{v}_previous_day2" for v in VARS))
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-client/1.0"}), timeout=120) as r:
                        body = r.read()
                    json.loads(body)
                    out.write_bytes(body)
                    print(out.name, len(body) // 1000, "kB", flush=True)
                    break
                except Exception as e:
                    print(out.name, "retry", e, flush=True)
                    time.sleep(20)
            time.sleep(4)


def weather_table(md) -> np.ndarray:
    """(days, 24, inputs) in local time; NaN before the archive starts."""
    from epf.smard import to_local_24h
    cols = {}
    for m in MODELS:
        for v in VARS:
            for i in range(len(POINTS)):
                cols[m, v, i] = []
    for m in MODELS:
        for f in sorted(RAW.glob(f"{m}_*.json")):
            for i, loc in enumerate(json.loads(f.read_text())):
                t = pd.to_datetime(loc["hourly"]["time"]).tz_localize("UTC")
                for v in VARS:
                    # sunshine at 12:00 is the mean of 11:00-12:00, while a price at 12:00 is for 12:00-13:00: move sunshine back one hour
                    when = t - pd.Timedelta(hours=1) if v == "shortwave_radiation" else t
                    cols[m, v, i].append(pd.Series(loc["hourly"][f"{v}_previous_day2"], index=when, dtype=float))
    out = np.full((len(md.days), 24, len(cols)), np.nan)
    pos = md.positions(FIRST, "2026-12-26")
    for j, k in enumerate(cols):
        s = pd.concat(cols[k])
        s = to_local_24h(s[~s.index.duplicated()].sort_index(), FIRST, "2026-12-26")
        out[pos, :, j] = s.to_numpy().reshape(-1, 24)
    return out


def proxy():
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from extreme.models import month_starts
    md = market()
    w = weather_table(md)
    n = len(POINTS)
    res, X = md.covariates["res_fc"], []
    for m in range(len(MODELS)):
        b = m * 3 * n
        wind, sun, temp = w[..., b:b + n] / 3.6, w[..., b + n:b + 2 * n], w[..., b + 2 * n:b + 3 * n]      # km/h -> m/s
        X += [1 / (1 + np.exp(-(wind - 8.5) / 1.6)), sun / 500, sun / 500 * (temp - 15) / 20]              # turbine curve, sun, warm panels produce less
    X = np.concatenate(X, -1)
    miss = np.isnan(X).any((1, 2))
    print("days with missing weather after the start:", int(miss[md.pos(FIRST):].sum()))
    X = np.nan_to_num(X)
    hour = np.broadcast_to(np.eye(24), (len(res), 24, 24)) * X[..., n:2 * n].mean(-1, keepdims=True)
    X = np.concatenate([X, hour], -1)
    p, first = np.full(res.shape, np.nan), md.pos(FIRST)
    for a, b in month_starts(md.days, "2024-05-01", "2026-12-26"):
        tr = np.arange(max(first, a - 450), a)
        tr = tr[~miss[tr]]
        s = StandardScaler().fit(X[tr].reshape(-1, X.shape[-1]))
        age = np.repeat(0.5 ** ((a - tr) / 180), 24)                                                       # newer days count more: capacity grows
        r = Ridge(alpha=30).fit(s.transform(X[tr].reshape(-1, X.shape[-1])), res[tr].ravel(), sample_weight=age)
        p[a:b] = np.maximum(r.predict(s.transform(X[a:b].reshape(-1, X.shape[-1]))), 0).reshape(-1, 24)
        p[a:b][miss[a:b]] = np.nan
    bad = np.isnan(p).any(1) & (md.days >= "2024-05-01")
    p[bad] = np.vstack([res[:1], res[:-1]])[bad]                                                           # no weather: use the value for D-1
    np.save(PRED / "res_proxy.npy", p)
    for y in (2024, 2025, 2026):
        k = (md.days.year == y) & np.isfinite(p[:, 0])
        lag = np.vstack([res[:1], res[:-1]])
        print(f"{y}: mean absolute gap to the SMARD forecast {np.abs(p - res)[k].mean() / 1000:.2f} GW (yesterday's value: {np.abs(lag - res)[k].mean() / 1000:.2f} GW; mean level {res[k].mean() / 1000:.1f} GW)")


def chronos():
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from chronos import Chronos2Pipeline
    from epf import chronos_model, forecasts
    from extreme.features import TAIL_LEVELS
    md, p = market(), np.load(PRED / "res_proxy.npy")
    pos = np.flatnonzero(np.isfinite(p[:, 0]))
    items = chronos_model.build_inputs(md, pos)
    for t, it in zip(pos, items):
        it["future_covariates"]["res_fc"] = p[t].astype(np.float32)
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", revision="915ec4364a8c2ad819c5cbfaf17fb092943969b0", device_map="cpu")
    q, m = pipe.predict_quantiles(items, prediction_length=24, quantile_levels=TAIL_LEVELS, batch_size=48)
    q = np.sort(np.stack([x[0].float().numpy() for x in q]), -1)
    full = np.load(PRED / "chronos_tails_B.npy")
    full[pos] = q
    np.save(PRED / "chronos_tails_W.npy", full)
    forecasts.make_frame(md, pos, np.stack([x[0].float().numpy() for x in m]), "chronos_W", q[..., 2:19:2]).to_parquet(PRED / "chronos_W.parquet", index=False)
    print("chronos_W saved", len(pos), "days")


{"download": download, "proxy": proxy, "chronos": chronos}[sys.argv[1]]()
