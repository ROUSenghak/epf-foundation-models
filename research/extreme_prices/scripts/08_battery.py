"""RQ8: does it earn more? A 1 MW / 2 MWh battery and a simple act-or-not alert decision. A simulation, not a trading result.

    python 08_battery.py validation | evaluation        (after 06_regimes.py)
"""
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from extreme import battery, registry, stats
from extreme.paths import METRICS, PRED
from extreme.setup import EVAL, VAL, best_detector, event, forecast, market, positions

phase = sys.argv[1]
period = EVAL if phase == "evaluation" else VAL
md, pos = market(), positions(period)
real = md.price[pos]
z = np.load(PRED / f"regime_forecasts_{phase}.npz")
F = {k: z[k].astype(float) for k in ("mix", "soft", "median", "direct correction", "lear", "dnn", "chronos", "tabpfn")}
F["naive"] = forecast("naive")[0][pos]
F["average day (last 28 days)"] = np.stack([md.price[d - 28:d].mean(0) for d in pos])
F["LEAR, strict information"], F["Chronos-2, strict information"] = forecast("lear_A")[0][pos], forecast("chronos_A")[0][pos]
F["perfect foresight"] = real
SET = {"base": {}, "no wear cost": {"cost": 0.0}, "wear 15 EUR/MWh": {"cost": 15.0}, "efficiency 80%": {"efficiency": 0.8}, "1 MWh": {"energy": 1.0}, "4 MWh": {"energy": 4.0}, "2 cycles": {"cycles": 2.0}}
jobs = [(s, k) for s in SET for k in (F if s == "base" else ("mix", "soft", "lear", "tabpfn", "average day (last 28 days)", "perfect foresight"))]
res = dict(zip(jobs, Parallel(n_jobs=5)(delayed(battery.profits)(F[k], real, **SET[s]) for s, k in jobs)))
rows = [{"assumption": s, "forecast": k, "EUR per day": v.mean(), "capture %": 100 * v.sum() / res[s, "perfect foresight"].sum(), "days with a loss": int((v < 0).sum())} for (s, k), v in res.items()]
t = pd.DataFrame(rows).round(2)
t.to_csv(METRICS / f"battery_{phase}.csv", index=False)
pd.DataFrame({k: v for (s, k), v in res.items() if s == "base"}, index=md.days[pos]).round(3).to_csv(METRICS / f"battery_daily_{phase}.csv")
print(t.to_string(index=False))
idx = stats.block_days(len(pos), 7, 2000)
for k in ("soft", "median", "tabpfn", "lear"):
    d = res["base", k] - res["base", "mix"]
    print(f"{k} - mix: {d.mean():.2f} EUR/day, 95% interval {np.percentile(d[idx].mean(1), [2.5, 97.5]).round(2)}")
ratios = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7])
rows = []
for name in ("high", "neg"):
    y = event(name)[0][pos].ravel()
    evtp = np.load(PRED / f"evt_{name}_width_gpd_{phase}.npy").ravel()
    point = ((forecast("mix")[0] > event(name)[1][:, None]) if name == "high" else (forecast("mix")[0] < 0))[pos].ravel().astype(float)
    for k, p in {"classifier": best_detector(name, first=period[0], last=period[1])[pos].ravel(), "mix + residual tail": evtp, "mix above/below the limit": point}.items():
        rows.append({"event": name, "alert from": k, **dict(zip(ratios, battery.alert_value(y, p, ratios)))})
t = pd.DataFrame(rows).round(3)
t.to_csv(METRICS / f"alert_value_{phase}.csv", index=False)
print(t.to_string(index=False))
registry.log(f"E07-battery-{phase}", "RQ8", "H6", setting="B, plus two strict forecasts", model="daily schedule optimisation", period=period, outputs=[f"metrics/battery_{phase}.csv", f"metrics/alert_value_{phase}.csv"])
