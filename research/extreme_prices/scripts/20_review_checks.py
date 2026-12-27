"""Secondary comparisons asked for by the second review (findings 20, 21, 22). Not planned, no correction for multiple testing.

    python 20_review_checks.py
"""
import re

import numpy as np
import pandas as pd

from extreme import evaluate as ev
from extreme import registry, stats
from extreme.paths import METRICS, PRED
from extreme.setup import EVAL, best_detector, detector, event, positions

pos, rows = positions(EVAL), []
MEASURES = {"AP": ev.ap, "Brier, sign reversed": lambda y, p: -ev.brier(y, p), "log loss, sign reversed": lambda y, p: -ev.log_loss(y, p)}


def compare(label, y, a, b):
    for m, f in MEASURES.items():
        r = stats.paired_bootstrap(f, y, a, b)
        rows.append({"comparison": label, "measure": m, "A": f(y.ravel(), a.ravel()), "B": f(y.ravel(), b.ravel()), "diff": r["diff"], "low": r["low"], "high": r["high"]})


for name in ("high", "neg"):
    tail = np.load(PRED / f"evt_{name}_width_empirical_evaluation.npy").astype(float)
    compare(f"{name}: selected classifier against mix + empirical residual tail", event(name)[0][pos], best_detector(name, "B", *EVAL)[pos], tail)
# same settings in both arms, as in the ablation tables (05_ablation.py)
for name, kind, kw in (("high", "lgbm", {}), ("neg", "logit_l2", {"C": 0.01})):
    arm = lambda g: detector(name, "B", "short", kind, g, *EVAL, **kw)[pos]
    compare(f"{name}: ABCDE against ABC, same settings ({kind})", event(name)[0][pos], arm("ABCDE"), arm("ABC"))
t = pd.DataFrame(rows).round(5)
t.to_csv(METRICS / "review_checks.csv", index=False)
print(t.to_string(index=False))

days = []
for name, s in (("high", "A"), ("high", "W"), ("high", "B"), ("neg", "A"), ("neg", "W"), ("neg", "B"), ("high200", "B")):
    a = pd.read_csv(METRICS / f"alerts_{name}_{s}.csv").query("score == 'CLASSIFIER (selected)'").iloc[0]
    hit, total = map(int, re.findall(r"\d+", a.days_detected))
    false = round(a.false_alarm_days_per_30d * len(pos) / 30)
    days.append({"event": name, "setting": s, "event days": total, "caught": hit, "alert days without any event hour": false, "recall (hours)": a.recall, "precision (hours)": a.precision, "false hours per 30 days": a.false_alarm_h_per_30d})
d = pd.DataFrame(days)
# a day can hold an alarm and an event at different hours: then it is neither caught nor false
d.to_csv(METRICS / "alert_days.csv", index=False)
print(d.to_string(index=False))
registry.log("E13-review-checks", "RQ3, RQ4", "secondary, asked for by the second review", setting="B; alert days A, W, B", period=EVAL, outputs=["metrics/review_checks.csv", "metrics/alert_days.csv"])
