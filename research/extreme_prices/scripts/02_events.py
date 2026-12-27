"""RQ1 and RQ2: how often extremes happen, how they cluster, and which market conditions surround them."""
import numpy as np
import pandas as pd
from scipy import stats as st

from extreme import events, registry
from extreme.paths import TABLES
from extreme.setup import event, market

md = market()
P, days, year = md.price, md.days, md.days.year.to_numpy()
load, res = md.covariates["load_fc"] / 1000, md.covariates["res_fc"] / 1000
resid = load - res
YEARS = range(2019, 2027)
TABLES.mkdir(parents=True, exist_ok=True)


def show(df, name, d=2):
    df = df.round(d)
    df.to_csv(TABLES / f"{name}.csv")
    print(f"\n== {name}\n{df.to_string()}")


# ---- distribution and dependence per year
rows = {}
for y in YEARS:
    p = P[year == y].ravel()
    x = p - np.tile(P[year == y].mean(0), (year == y).sum())
    rows[y] = {"mean": p.mean(), "median": np.median(p), "sd": p.std(), "skew": st.skew(p), "excess_kurtosis": st.kurtosis(p),
               "q01": np.quantile(p, .01), "q99": np.quantile(p, .99), "min": p.min(), "max": p.max(),
               "upper_tail": (np.quantile(p, .99) - np.median(p)) / p.std(), "lower_tail": (np.median(p) - np.quantile(p, .01)) / p.std(),
               "acf_24h": np.corrcoef(p[24:], p[:-24])[0, 1], "acf_168h": np.corrcoef(p[168:], p[:-168])[0, 1],
               "acf_abs_24h": np.corrcoef(np.abs(x[24:]), np.abs(x[:-24]))[0, 1]}
show(pd.DataFrame(rows).T, "distribution_by_year")

# ---- frequency, episodes, persistence
rows, eps = [], {}
for name in ("high", "neg", "high200"):
    y, u, _ = event(name)
    e = events.episodes(y, P, days, u)
    e["year"], eps[name] = e.start.dt.year, e
    d = np.nan_to_num(y).max(1)
    for k in YEARS:
        m, g = year == k, e[e.year == k]
        ok = m & ~np.isnan(y[:, 0])
        prev = np.r_[0, d[:-1]]
        rows.append({"event": name, "year": k, "hours": int(np.nansum(y[m])), "share_%": 100 * np.nanmean(y[ok]) if ok.any() else np.nan,
                     "days": int(d[m].sum()), "episodes": len(g), "mean_h": g.hours.mean(), "longest_h": g.hours.max(),
                     "P(day)": d[ok].mean(), "P(day|event day before)": d[ok & (prev == 1)].mean() if (ok & (prev == 1)).any() else np.nan})
show(pd.DataFrame(rows).set_index(["event", "year"]), "events_by_year")
for name, e in eps.items():
    e.drop(columns=["first", "last"]).round(2).to_csv(TABLES / f"episodes_{name}.csv", index=False)

# clustering of event days, against the same number of days spread at random
rng, rows = np.random.default_rng(42), []
for name in ("high", "neg", "high200"):
    d = np.nan_to_num(event(name)[0]).max(1)[year >= 2019]
    at = np.flatnonzero(d)
    gaps = np.diff(at)
    rand = [np.mean(np.diff(np.sort(rng.choice(len(d), len(at), replace=False))) == 1) for _ in range(500)]
    h = np.nan_to_num(event(name)[0]).ravel()
    runs = {r: len(events.episodes(event(name)[0], P, days, 0, max_gap=r - 1)) / h.sum() for r in (1, 24, 72)}
    rows.append({"event": name, "event_days": len(at), "next_day_also_%": 100 * np.mean(gaps == 1), "random_%": 100 * np.mean(rand),
                 "random_97.5%": 100 * np.quantile(rand, .975), "median_gap_days": np.median(gaps), "longest_gap_days": gaps.max(),
                 **{f"extremal_index_run{r}h": v for r, v in runs.items()}})
show(pd.DataFrame(rows).set_index("event"), "clustering")

# ---- market conditions (association only)
rank = lambda x: st.rankdata(x) / len(x)
rows = []
for name in ("high", "neg"):
    y = event(name)[0]
    for k in range(2023, 2027):
        m = year == k
        e = np.nan_to_num(y[m]).ravel().astype(bool)
        v = {"load": load[m], "wind_solar": res[m], "residual": resid[m], "ramp3h": (resid - np.c_[np.repeat(resid[:, :1], 3, 1), resid[:, :-3]])[m]}
        rows.append({"event": name, "year": k, **{f"{a} event": b.ravel()[e].mean() for a, b in v.items()}, **{f"{a} other": b.ravel()[~e].mean() for a, b in v.items()},
                     "residual pct rank": 100 * np.median(rank(resid[m].ravel())[e]), "weekend_%": 100 * np.repeat(days[m].dayofweek >= 5, 24)[e].mean()})
show(pd.DataFrame(rows).set_index(["event", "year"]), "market_conditions", 1)

rows = []
for name in ("high", "neg"):
    y = event(name)[0]
    m = (year >= 2023)
    dec = np.ceil(10 * np.vstack([rank(resid[year == k].ravel()).reshape(-1, 24) for k in range(2023, 2027)]))
    r = pd.DataFrame({"decile": dec.ravel(), "y": y[m].ravel()}).groupby("decile").y.mean() * 100
    rows.append(r.rename(name))
show(pd.concat(rows, axis=1), "event_rate_by_residual_decile")

# hour of day and month
for name in ("high", "neg"):
    y, m = event(name)[0], year >= 2023
    print(name, "share of events by hour", (100 * y[m].sum(0) / y[m].sum()).round(1).tolist())
    print(name, "events by month", pd.Series(y[m].sum(1), index=days[m]).groupby([days[m].year, days[m].month]).sum().unstack(0).astype(int).T.to_string())

registry.log("E00-events", "RQ1, RQ2", "Extremes cluster in time and with residual demand", outputs=["tables/events_by_year.csv", "tables/clustering.csv", "tables/market_conditions.csv"],
             setting="descriptive", finding="see RESULTS.md")
