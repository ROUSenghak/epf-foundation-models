"""Choose everything on the validation period (July 2024 - December 2025): best direct score, best classifier, class weights,
window, feature groups. Prints and saves nothing about 2026.

    python 03_validate.py high B short        # one event, setting and training span per process
"""
import itertools
import sys
import time

import pandas as pd

from extreme import evaluate as ev
from extreme import registry
from extreme.paths import METRICS
from extreme.setup import BUDGET, PROTOCOL, VAL, detector, direct_scores, event, positions

name, setting, span = sys.argv[1:4]
pos = positions(VAL)
y = event(name)[0]
rows, t0 = [], time.time()


def add(label, s, **info):
    rows.append({"event": name, "setting": setting, "span": span, "model": label, **info, **ev.ranking_scores(y[pos].ravel(), s[pos].ravel(), len(pos), BUDGET)})


for k, s in direct_scores(name, setting).items():
    add(k, s, kind="direct")

fit = lambda kind, groups="ABCDE", **kw: detector(name, setting, span, kind, groups, **kw)
for kind, grid in PROTOCOL["grid"].items():
    for kw in grid:
        add(f"{kind} {kw or ''}".strip(), fit(kind, **kw), kind=kind, params=kw)
        if setting == "B" and span == "short":                      # the control of H2 gets its own settings, from the same grid
            add(f"[ABC only] {kind} {kw or ''}".strip(), fit(kind, "ABC", **kw), kind=kind, params=kw, note="ABC")
for kind, balanced in itertools.product(("logit_l2", "lgbm"), (True,)):
    add(f"{kind} class weights", fit(kind, balanced=balanced), kind=kind, params={"balanced": True}, note="ablation")
if span == "long":
    for kind in ("logit_l2", "lgbm"):
        add(f"{kind} 2-year window", fit(kind, window_days=730), kind=kind, params={"window_days": 730}, note="ablation")
METRICS.mkdir(parents=True, exist_ok=True)
r = pd.DataFrame(rows)
r.to_csv(METRICS / f"validation_{name}_{setting}_{span}.csv", index=False)
print(f"{name} {setting} {span}: {time.time() - t0:.0f} s\n{r.sort_values('AP', ascending=False)[['model', 'events', 'AP', 'recall_at_budget', 'ROC_AUC']].round(3).to_string(index=False)}")
registry.log(f"E01-validate-{name}-{setting}-{span}", "RQ3", "H1/H1n, H2/H2n", setting=setting, model=f"{len(r)} candidates", period=VAL, outputs=[f"metrics/validation_{name}_{setting}_{span}.csv"], decision="see configs/selected.yaml")
