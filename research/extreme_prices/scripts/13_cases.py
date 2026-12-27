"""Case studies chosen by rule, not by hand, plus feature importance of the selected high-price classifier."""
import json

import numpy as np
import pandas as pd

from extreme import evaluate as ev
from extreme import models, registry
from extreme.paths import METRICS, PRED, SEED, TABLES
from extreme.setup import BUDGET, EVAL, LONG, SHORT, VAL, best_detector, event, forecast, market, positions, selected, table

md, SEL = market(), selected()
P, days = md.price, md.days
pos, vpos = positions(EVAL), positions(VAL)
span = np.r_[vpos, pos]
(yh, u, _), yn = event("high"), event("neg")[0]
mix, q = forecast("mix")
tab, chro = forecast("tabpfn")[0], forecast("chronos")[0]
prob = {}
cut = {}
for n, y in (("high", yh), ("neg", yn)):
    prob[n] = np.where(np.arange(len(P))[:, None] < pos[0], best_detector(n), best_detector(n, first=EVAL[0], last=EVAL[1]))
    cut[n] = ev.recall_at_budget(y[vpos].ravel(), prob[n][vpos].ravel(), BUDGET, len(vpos))[1]
err, width = np.abs(P - mix), q[..., 8] - q[..., 0]
sev = np.where(yh == 1, P - u[:, None], 0).sum(1)
hit, alert = ((prob["high"] >= cut["high"]) & (yh == 1)).any(1), (prob["high"] >= cut["high"]).any(1)
inp = np.zeros(len(P), bool)
inp[pos] = True


def top(score, mask):
    """Best day of 2026 by `score` among those in `mask`."""
    s = np.where(mask & inp, score, -np.inf)
    return int(np.argmax(s)) if np.isfinite(s).any() else None


naive_e = np.abs(P - forecast("naive")[0]).mean(1)
CASES = {
    "20 January 2025": md.pos("2025-01-20"),
    "most severe high-price day with an alert": top(sev, hit),
    "most severe high-price day without any alert": top(sev, ~alert & (yh.max(1) == 1)),
    "deepest negative price with an alert": top(-P.min(1), ((prob["neg"] >= cut["neg"]) & (yn == 1)).any(1)),
    "false alarm with the highest probability": top(prob["high"].max(1), yh.max(1) == 0),
    "largest error where the 80% range was narrower than its median": top(np.where(width < np.median(width[pos]), err, 0).max(1), inp),
    "largest disagreement between the two foundation models": top(np.abs(tab - chro).max(1), inp),
    "simple copy of a past day beats the mix by the most": top(err.mean(1) - naive_e, inp),
}
rows = []
for k, d in CASES.items():
    if d is None:
        rows.append({"case": k, "day": "none"})
        continue
    h = int(np.argmin(P[d])) if "negative" in k else int(np.argmax(np.where(width[d] < np.median(width[pos]), err[d], 0))) if "narrower" in k else int(np.argmax(np.abs(tab - chro)[d])) if "disagreement" in k else int(np.argmax(P[d]))
    rows.append({"case": k, "day": str(days[d].date()), "weekday": days[d].day_name()[:3], "hour": h, "price": P[d, h], "threshold": u[d], "mix": mix[d, h], "chronos": chro[d, h], "tabpfn": tab[d, h],
                 "lear": forecast("lear")[0][d, h], "naive": forecast("naive")[0][d, h], "q10": q[d, h, 0], "q90": q[d, h, 8], "P(high)": prob["high"][d, h], "P(neg)": prob["neg"][d, h], "alert cut-off": cut["neg" if "negative" in k else "high"],
                 "event hours": int((yn if "negative" in k else yh)[d].sum()), "residual demand GW": (md.covariates["load_fc"] - md.covariates["res_fc"])[d, h] / 1000,
                 "wind+solar GW": md.covariates["res_fc"][d, h] / 1000, "day MAE mix": err[d].mean(), "day MAE naive": naive_e[d], "price same hour D-1": P[d - 1, h]})
t = pd.DataFrame(rows).round(3)
t.to_csv(TABLES / "case_studies.csv", index=False)
print(t.T.to_string())

# importance: how much AP on 2026 is lost when one input is shuffled across days (same hour), model fitted on data to end of 2025
for name, y in (("high", yh), ("neg", yn)):
    c = SEL["classifier"][name]["B"]
    tb = table(name, "B", c["span"])
    X, Y = tb.x.to_numpy(np.float32), y.ravel()
    a = md.pos(SHORT if c["span"] == "short" else LONG)
    kw = {k: v for k, v in c.get("params", {}).items() if k != "window_days"}
    m = models.make(c["kind"], **kw).fit(X[24 * a:24 * pos[0]], Y[24 * a:24 * pos[0]].astype(int))
    te = X[24 * pos[0]:24 * (pos[-1] + 1)].reshape(len(pos), 24, -1)
    yt, rng = y[pos].ravel(), np.random.default_rng(SEED)
    base = ev.ap(yt, m.predict_proba(te.reshape(-1, te.shape[-1]))[:, 1])
    perms, corr = [rng.permutation(len(pos)) for _ in range(3)], []
    cols = list(tb.x.columns)
    units = {**{f"group {g}": tb.groups[g] for g in tb.groups}, **{k: [k] for k in cols}}
    for k, cs in units.items():
        j, loss = [cols.index(v) for v in cs], []
        for pm in perms:
            z = te.copy()
            z[:, :, j] = te[pm][:, :, j]
            loss.append(base - ev.ap(yt, m.predict_proba(z.reshape(-1, z.shape[-1]))[:, 1]))
        corr.append({"event": name, "input": k, "AP lost": np.mean(loss), "sd": np.std(loss)})
    r = pd.DataFrame(corr).sort_values("AP lost", ascending=False).round(4)
    r.to_csv(METRICS / f"importance_{name}.csv", index=False)
    print(f"\n{name}: AP of the single model {base:.3f}\n{r.head(14).to_string(index=False)}")
registry.log("E10-cases-importance", "interpretability", "-", setting="B", period=EVAL, outputs=["tables/case_studies.csv", "metrics/importance_high.csv", "metrics/importance_neg.csv"])
