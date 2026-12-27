"""Can we tell in advance when the mix will be badly wrong? Large error = above the 95% quantile of its errors in the past 90 days.

    python 07_failures.py validation | evaluation
"""
import sys

import numpy as np
import pandas as pd

from extreme import evaluate as ev
from extreme import events, models, registry, stats
from extreme.paths import METRICS, PRED
from extreme.setup import BUDGET, EVAL, SHORT, VAL, detector, forecast, market, positions, selected, table

phase = sys.argv[1]
period = EVAL if phase == "evaluation" else VAL
md, pos = market(), positions(period)
mix, q = forecast("mix")
err = np.abs(md.price - mix)
lim = np.full(len(err), np.nan)
a0 = md.pos(SHORT)
lim[a0 + 90:] = events.rolling_threshold(err[a0:], 90, 0.95)[90:]
y = events.label_high(err, lim)
tab, chro = forecast("tabpfn")[0], forecast("chronos")[0]
c = selected()["regime_detectors"]["high"]
S = {"width of the 80% range": q[..., 8] - q[..., 0], "width / limit": (q[..., 8] - q[..., 0]) / lim[:, None], "disagreement": np.abs(tab - chro), "forecast level": mix, "|forecast - 90-day median|": np.abs(mix - np.array([np.median(md.price[max(0, d - 90):d]) if d else 0 for d in range(len(mix))])[:, None]),
     "error at this hour, last 7 days": np.nanmean([np.r_[np.full((k, 24), np.nan), err[:-k]] for k in range(1, 8)], axis=0),
     "P(high price)": detector("high", "B", "short", c["kind"], first=period[0], last=period[1], **c.get("params", {}))}
t = table("high", "B", "short")
for kind in ("logit_l2", "lgbm"):
    S[f"classifier ({kind})"] = models.walk_forward(t.x, y, md.days, *period, train_from=SHORT, kind=kind)
S["classifier (lgbm), without D and E"] = models.walk_forward(t.x[t.cols("ABC")], y, md.days, *period, train_from=SHORT, kind="lgbm")
yy, rows, cover = y[pos].ravel(), [], []
E = err[pos]
for k, s in S.items():
    v = s[pos]
    rows.append({"score": k, **ev.ranking_scores(yy, v.ravel(), len(pos), BUDGET), "spearman with error": pd.Series(v.ravel()).corr(pd.Series(E.ravel()), method="spearman")})
S["perfect knowledge"] = err
for k, s in S.items():
    for unit, v, e in (("hour", s[pos].ravel(), E.ravel()), ("day", s[pos].mean(1), E.mean(1))):
        o = np.argsort(v, kind="stable")
        risk = np.cumsum(e[o]) / np.arange(1, len(e) + 1)
        cover += [{"score": k, "unit": unit, "coverage": cv, "MAE kept": risk[int(round(cv * len(e))) - 1]} for cv in np.arange(0.5, 1.001, 0.05)]
r = pd.DataFrame(rows).round(4)
r.to_csv(METRICS / f"failures_{phase}.csv", index=False)
cv = pd.DataFrame(cover)
cv.to_csv(METRICS / f"risk_coverage_{phase}.csv", index=False)
np.savez_compressed(PRED / f"failures_{phase}.npz", y=y[pos], **{k: v[pos].astype(np.float32) for k, v in S.items()})
print(phase, "\n", r.to_string(index=False))
print(cv[cv.coverage.round(2).isin([0.8, 0.9, 1.0])].pivot_table(index="score", columns=["unit", "coverage"], values="MAE kept").round(2).to_string())
registry.log(f"E06-failures-{phase}", "forecast failure", "H5", setting="B", model="logit_l2, lgbm, single scores", train_from=SHORT, period=period, outputs=[f"metrics/failures_{phase}.csv"])
