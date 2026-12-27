"""RQ4: which feature groups carry the signal? Same model, same days, groups switched on and off.

    python 05_ablation.py high lgbm validation
"""
import json
import sys

import pandas as pd

from extreme import evaluate as ev
from extreme import registry
from extreme.paths import METRICS
from extreme.setup import BUDGET, EVAL, VAL, detector, event, positions

name, kind, phase = sys.argv[1:4]
kw = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
period = EVAL if phase == "evaluation" else VAL
y, pos, rows = event(name)[0], positions(period), []
for g in ("A", "B", "C", "D", "E", "AB", "ABC", "ABCD", "ABCE", "ABCDE", "ABDE", "CDE"):
    p = detector(name, "B", "short", kind, g, *period, **kw)[pos].ravel()
    rows.append({"event": name, "model": kind, "groups": g, **ev.ranking_scores(y[pos].ravel(), p, len(pos), BUDGET), "log_loss": ev.log_loss(y[pos].ravel(), p),
                 "brier": ev.brier(y[pos].ravel(), p)})
t = pd.DataFrame(rows).round(4)
t.to_csv(METRICS / f"ablation_{name}_{kind}_{phase}.csv", index=False)
print(t.drop(columns=["events", "prevalence"]).to_string(index=False))
registry.log(f"E04-ablation-{name}-{kind}-{phase}", "RQ4", "H2/H2n", setting="B", model=kind, hyperparameters=kw, period=period, outputs=[f"metrics/ablation_{name}_{kind}_{phase}.csv"])
