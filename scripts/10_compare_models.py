"""Compare every model on 2024 and 2025: error, significance, probabilistic scores, price regimes, battery value.

    PYTHONPATH=src python scripts/10_compare_models.py
"""
import warnings

import numpy as np
import pandas as pd

from epf import config, data, forecasts
from epf.experiments import battery_backtest

warnings.filterwarnings("ignore")
config.use_market("DE_RECENT")
D = config.FORECAST_DIR.parent / "second_year"
MD = data.load_market()
RNG = np.random.default_rng(config.SEED)


def read(year):
    get = lambda n: pd.read_parquet(D / f"{n}.parquet")
    fc = forecasts.load_all()
    new = year == 2025
    return {
        "naive": fc[fc.model == "naive"] if new else get("naive_2024"),
        "lear4": get(f"lear_4windows_{year}"),
        "dnn": get(f"dnn_{year}"),
        "tabpfn2": get(f"tabpfn2_{year}"),
        "chronos2": fc[fc.model == "chronos2_zs_covariates"] if new else get("chronos2_zs_covariates_2024"),
    }


def interval(x, B=4000):
    """95% interval of the mean daily gain, resampling whole weeks."""
    x = x.to_numpy()
    n = len(x)
    s = [np.concatenate([x[i:i + 7] for i in RNG.integers(0, n - 6, n // 7 + 1)])[:n].mean() for _ in range(B)]
    return np.percentile(s, [2.5, 97.5]).round(2)


for year in (2024, 2025):
    pos = MD.positions(f"{year}-01-01", f"{year}-12-31")
    truth = MD.price[pos]
    P, Q = {}, {}
    for name, f in read(year).items():
        f = f.sort_values(["day", "hour"])
        assert len(f) == truth.size and not f.duplicated(["day", "hour"]).any(), name
        assert np.allclose(f.actual.to_numpy(), truth.ravel()) and f.point.notna().all(), name
        P[name] = f.point.to_numpy().reshape(truth.shape)
        if f[config.QCOLS].notna().all().all():
            Q[name] = f[config.QCOLS].to_numpy().reshape(*truth.shape, -1)
    P["chronos2+tabpfn2"] = (P["chronos2"] + P["tabpfn2"]) / 2
    if {"chronos2", "tabpfn2"} <= set(Q):
        Q["chronos2+tabpfn2"] = (Q["chronos2"] + Q["tabpfn2"]) / 2
    day = pd.DataFrame({n: np.abs(p - truth).mean(1) for n, p in P.items()}, index=MD.days[pos])
    month = day.groupby(day.index.month).mean()

    lo, hi = np.quantile(truth, [0.05, 0.95])
    t = pd.DataFrame({"MAE": day.mean()})
    t["top 5% prices"] = [np.abs(p - truth)[truth >= hi].mean() for p in P.values()]
    t["negative prices"] = [np.abs(p - truth)[truth < 0].mean() for p in P.values()]
    long = pd.concat([forecasts.make_frame(MD, pos, p, n) for n, p in P.items()])
    t["battery %"] = 100 * battery_backtest(long).set_index("model")["capture_rate"]
    q = np.array(config.QUANTILES)
    for n, v in Q.items():
        e = truth[..., None] - v
        t.loc[n, "pinball"] = np.maximum(q * e, (q - 1) * e).mean()
        t.loc[n, "80% range hit"] = 100 * ((truth >= v[..., 0]) & (truth <= v[..., -1])).mean()
    print(f"\n===== {year}: {len(day)} days\n{t.round(2).to_string()}")
    for a, b in (("tabpfn2", "lear4"), ("tabpfn2", "dnn"), ("chronos2", "tabpfn2"), ("chronos2+tabpfn2", "chronos2"),
                 ("chronos2+tabpfn2", "tabpfn2")):
        g = day[b] - day[a]
        print(f"{a} beats {b} by {g.mean():.2f} ({100 * g.mean() / day[b].mean():.1f}%), 95% interval {interval(g)}, "
              f"months won {(month[a] < month[b]).sum()}/12, halves {g[:len(g)//2].mean():.2f} / {g[len(g)//2:].mean():.2f}")
