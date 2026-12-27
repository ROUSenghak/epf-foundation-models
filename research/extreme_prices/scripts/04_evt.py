"""RQ5: tail models. Part 1 describes the tails of raw prices and of forecast residuals (data to the end of 2025).
Part 2 turns the mix into event probabilities with normal, empirical and Pareto residual tails.

    python 04_evt.py describe | validation | evaluation
"""
import sys

import numpy as np
import pandas as pd

from extreme import evaluate as ev
from extreme import evt, registry
from extreme.paths import METRICS, PRED, TABLES
from extreme.setup import EVAL, SHORT, VAL, event, forecast, market, positions

phase = sys.argv[1]
period = EVAL if phase == "evaluation" else VAL
md = market()
P, days = md.price, md.days
mix, q = forecast("mix")
width = np.maximum(q[..., 8] - q[..., 0], 2.0) / evt.Z80
flat = np.full(P.shape, 1.0)

if phase == "describe":
    rows = []
    for label, a, b in (("raw price 2019-2025", "2019-01-01", "2025-12-31"), ("raw price 2023-2025", "2023-01-01", "2025-12-31")):
        pos = md.positions(a, b)
        x, yrs = P[pos].ravel(), len(pos) / 365.25
        for side, v in (("upper", x), ("lower", -x)):
            for lev in (0.95, 0.98, 0.99):
                u = np.quantile(v, lev)
                at, c, mx = evt.decluster(v, u, 24)
                xi, s = evt.fit_gpd(v[at] - u)
                bs = evt.bootstrap_gpd(v[at] - u, c)
                xc, sc = evt.fit_gpd(mx - u + 1e-6)
                rl = evt.return_level(u, xc, sc, len(mx) / yrs, [1, 5])
                sgn = 1 if side == "upper" else -1
                rows.append({"series": label, "tail": side, "level": lev, "u": sgn * u, "n": len(at), "clusters": len(mx), "xi": xi, "xi_low": np.quantile(bs[:, 0], .025),
                             "xi_high": np.quantile(bs[:, 0], .975), "sigma": s, "xi_cluster_max": xc, "extremal_index": evt.extremal_index_intervals(v, u),
                             "return_1y": sgn * rl[0], "return_5y": sgn * rl[1]})
    pos = md.positions("2024-01-01", "2025-12-31")
    for label, sc in (("mix residual", flat), ("mix residual / width", width)):
        z = ((P - mix) / sc)[pos].ravel()
        for side, v in (("upper", z), ("lower", -z)):
            for lev in (0.95, 0.98):
                u = np.quantile(v, lev)
                at, c, mx = evt.decluster(v, u, 24)
                xi, s = evt.fit_gpd(v[at] - u)
                bs = evt.bootstrap_gpd(v[at] - u, c)
                rows.append({"series": label, "tail": side, "level": lev, "u": u, "n": len(at), "clusters": len(mx), "xi": xi, "xi_low": np.quantile(bs[:, 0], .025),
                             "xi_high": np.quantile(bs[:, 0], .975), "sigma": s, "extremal_index": evt.extremal_index_intervals(v, u)})
    t = pd.DataFrame(rows).round(3)
    t.to_csv(TABLES / "evt_gpd_fits.csv", index=False)
    print(t.to_string(index=False))
    # is a single tail stable over time? weekly maxima (GEV) and yearly GPD fits
    from scipy import stats as st
    rows = []
    for y in range(2019, 2026):
        p = P[days.year == y]
        wk = p[: len(p) // 7 * 7].reshape(-1, 168).max(1)
        c, loc, sc = st.genextreme.fit(wk, -0.1, loc=np.median(wk), scale=wk.std() * 0.78)   # a sensible start: the default one failed for 2021
        u = np.quantile(p, .98)
        xi, s = evt.fit_gpd(p[p > u] - u)
        rows.append({"year": y, "gev_xi": -c, "gev_loc": loc, "gev_scale": sc, "gev_KS_p": st.kstest(wk, "genextreme", (c, loc, sc)).pvalue, "gpd_u98": u, "gpd_xi": xi, "gpd_sigma": s})
    t = pd.DataFrame(rows).round(3)
    t.to_csv(TABLES / "evt_by_year.csv", index=False)
    print(t.to_string(index=False))
    raise SystemExit

pos, rows, cal = positions(period), [], []
first, last = period
for name in ("high", "neg", "high200", "high300"):
    y, u, _ = event(name)
    for sname, sc in (("constant", flat), ("width", width)):
        for tail in ("normal", "empirical", "gpd"):
            p, fits = evt.conditional_sf(P, mix, sc, u, days, first, last, SHORT, tail)
            p = 1 - p if name == "neg" else p
            np.save(PRED / f"evt_{name}_{sname}_{tail}_{phase}.npy", p[pos].astype(np.float32))
            yy, pp = y[pos].ravel(), p[pos].ravel()
            rows.append({"event": name, "scale": sname, "tail": tail, "AP": ev.ap(yy, pp), **ev.probability_scores(yy, pp), "prevalence": yy.mean()})
            if name == "high":
                z = ((P - mix) / sc)
                for a in (0.95, 0.99, 0.995, 0.999):
                    over = sum((z[f:g] > d.upper_quantile(a)).sum() for (f, d), g in zip(fits, [x[0] for x in fits[1:]] + [pos[-1] + 1]))
                    cal.append({"scale": sname, "tail": tail, "level": a, "expected": (1 - a) * len(yy), "observed": int(over)})
t = pd.DataFrame(rows).round(5)
t.to_csv(METRICS / f"evt_probabilities_{phase}.csv", index=False)
print(t.to_string(index=False))
t = pd.DataFrame(cal).pivot_table(index=["scale", "tail"], columns="level", values="observed")
t = pd.concat([t, pd.DataFrame({a: [(1 - a) * len(pos) * 24] for a in t.columns}, index=pd.MultiIndex.from_tuples([("expected", "")]))])
t.to_csv(METRICS / f"evt_tail_counts_{phase}.csv")
print("hours above the predicted upper quantile\n", t.round(1).to_string())
registry.log(f"E03-evt-{phase}", "RQ5", "H3", setting="B", model="mix + residual tail", train_from=SHORT, period=period, outputs=[f"metrics/evt_probabilities_{phase}.csv"])
