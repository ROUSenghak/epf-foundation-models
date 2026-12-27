"""RQ6: do event probabilities improve the price forecast itself?

    python 06_regimes.py validation | evaluation
"""
import sys

import numpy as np
import pandas as pd

from extreme import events, evt, regime, registry, stats
from extreme.models import month_starts
from extreme.paths import METRICS, PRED, SEED
from extreme.setup import EVAL, SHORT, VAL, detector, event, forecast, market, positions, selected, table

phase = sys.argv[1]
period = EVAL if phase == "evaluation" else VAL
md, pos = market(), positions(period)
P, days = md.price, md.days
mix, q = forecast("mix")
scale = np.maximum(q[..., 8] - q[..., 0], 2.0) / evt.Z80
yh, u, _ = event("high")
reg = events.regimes(P, u)

# regime probabilities always come from the short-span detectors: they share the information set of the mix
c = selected()["regime_detectors"]
pi = regime.probabilities(*[detector(n, "B", "short", c[n]["kind"], first=period[0], last=period[1], **c[n].get("params", {})) for n in ("neg", "high")])
hour = np.tile(np.arange(24), (len(days), 1))
tab, tp = forecast("tabpfn")[0], forecast("chronos")[0]
inputs = np.stack([(u[:, None] - mix) / scale, mix / scale, (tab - tp) / scale, np.log(scale), np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)], -1)
F = {"mix": mix, **regime.forecasts(P, mix, scale, reg, pi, np.clip(inputs, -20, 20), days, *period, train_from=SHORT)}

# the simple alternative: one model corrects the error of the mix, without regimes
from lightgbm import LGBMRegressor                                                            # noqa: E402
x = table("high", "B", "short").x.to_numpy(np.float32)
z, direct = ((P - mix) / scale).ravel(), np.full(P.size, np.nan)
a0 = md.pos(SHORT)
for a, b in month_starts(days, *period):
    tr = np.arange(24 * a0, 24 * a)
    m = LGBMRegressor(objective="l1", n_estimators=200, learning_rate=0.03, num_leaves=7, min_child_samples=50, subsample=0.7, subsample_freq=1,
                      colsample_bytree=0.5, reg_lambda=10, n_jobs=3, random_state=SEED, verbose=-1).fit(x[tr], z[tr])
    direct[24 * a:24 * b] = m.predict(x[24 * a:24 * b])
F["direct correction"] = mix + scale * direct.reshape(-1, 24)
for m in ("lear", "dnn", "chronos", "tabpfn"):
    F[m] = forecast(m)[0]

r, e0 = reg[pos], np.abs(P - mix)[pos]
rows = []
for k, f in F.items():
    e = np.abs(P - f)[pos]
    dm = stats.dm_hac(e0.mean(1), e.mean(1))
    rows.append({"model": k, "MAE": e.mean(), "RMSE": np.sqrt(((P - f)[pos] ** 2).mean()), "MAE negative": e[r == 0].mean(), "MAE normal": e[r == 1].mean(),
                 "MAE high": e[r == 2].mean(), "bias high": (f - P)[pos][r == 2].mean(), "gain over mix": dm["mean"], "DM p": dm["p"]})
t = pd.DataFrame(rows).round(3)
t.to_csv(METRICS / f"regimes_{phase}.csv", index=False)
np.savez_compressed(PRED / f"regime_forecasts_{phase}.npz", days=days[pos].astype("int64"), **{k: v[pos].astype(np.float32) for k, v in F.items()})
print(phase, "hours per regime:", np.bincount(r.ravel().astype(int)), "\n", t.to_string(index=False))
registry.log(f"E05-regimes-{phase}", "RQ6", "H4", setting="B", model="soft/hard/median regime mixture, direct correction", train_from=SHORT, period=period,
             hyperparameters={"ridge_alpha": 100}, outputs=[f"metrics/regimes_{phase}.csv", f"predictions/regime_forecasts_{phase}.npz"])
