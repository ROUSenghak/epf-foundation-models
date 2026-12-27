"""Would any score have raised an alarm on 20 January 2025? Every score against its own cut-off from the validation period.

The cut-offs were set on July 2024 - December 2025, which contains that day, so this is a look back and not a forecast test.
"""
import numpy as np
import pandas as pd

from extreme import evaluate as ev
from extreme import registry
from extreme.paths import PRED, TABLES
from extreme.setup import BUDGET, VAL, best_detector, detector, direct_scores, event, market, positions, selected

vp, d = positions(VAL), market().pos("2025-01-20")
y = event("high")[0]
S = {f"{k} ({s})": v for s, tag in (("B", ""), ("A", "_A"), ("W", "_W")) for k, v in direct_scores("high", s).items() if tag in k}
S |= {f"selected classifier ({s})": best_detector("high", s) for s in ("B", "A", "W")}
S |= {f"{k} (B)": detector("high", "B", "short", k, **p) for k, p in selected()["families"]["high"].items()}
for t in ("gpd", "empirical"):
    S[f"mix + {t} residual tail (B)"] = np.full(y.shape, np.nan)
    S[f"mix + {t} residual tail (B)"][vp] = np.load(PRED / f"evt_high_width_{t}_validation.npy")
rows = []
for k, s in S.items():
    cut = ev.recall_at_budget(y[vp].ravel(), s[vp].ravel(), BUDGET, len(vp))[1]
    rows.append({"score": k, "highest value of the day": s[d].max(), "cut-off": cut, "alarm hours": " ".join(map(str, np.flatnonzero(s[d] >= cut))), "extreme hours found": int(((s[d] >= cut) & (y[d] == 1)).sum())})
t = pd.DataFrame(rows).round(4)
t.to_csv(TABLES / "spike_2025_01_20.csv", index=False)
print(t.to_string(index=False), f"\n{(t['alarm hours'] != '').sum()} of {len(t)} scores raise an alarm")
registry.log("E12-spike-check", "RQ3", "-", setting="A, W, B", period=["2025-01-20", "2025-01-20"], outputs=["tables/spike_2025_01_20.csv"], finding="only the random forest crosses its cut-off, at 17:00 (0.162 against 0.152)")
