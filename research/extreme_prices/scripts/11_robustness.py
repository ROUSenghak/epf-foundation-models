"""RQ7: do the main comparisons survive other definitions, years, seasons and training windows?

The classifier keeps the settings chosen for the primary event. Run the parts in parallel:
    python 11_robustness.py definitions 90        # one threshold window per process
    python 11_robustness.py fixed | periods | windows
"""
import sys

import numpy as np
import pandas as pd

from extreme import evaluate as ev
from extreme import features, registry, stats
from extreme.paths import METRICS
from extreme.setup import EVAL, LONG, PROTOCOL, SHORT, VAL, detector, direct_scores, event, market, positions, selected

part = sys.argv[1]
md, pos = market(), positions(EVAL)
SEL = selected()


def compare(name, label, where=pos, cfg=None, setting="B", period=EVAL, B=300, **d):
    y = event(name, **d)[0][where]
    key = name if name in ("neg", "high") else "high200"            # fixed limits use the choices made for 200 EUR/MWh
    c = cfg or SEL["classifier"][key][setting]
    p = detector(name, setting, c["span"], c["kind"], first=period[0], last=period[1], **d, **c.get("params", {}))[where]
    s = direct_scores(name, setting, **d)[SEL["baseline"][key][setting]][where]
    if y.sum() < 10:
        return {"case": label, "events": int(y.sum())}
    r = stats.paired_bootstrap(ev.ap, y, p, s, B=B)
    return {"case": label, "events": int(y.sum()), "event_days": int(y.max(1).sum()), "AP classifier": ev.ap(y.ravel(), p.ravel()), "AP direct": ev.ap(y.ravel(), s.ravel()), "diff": r["diff"], "low": r["low"], "high": r["high"]}


rows, tag = [], part
if part == "definitions":
    w = int(sys.argv[2])
    tag = f"{part}_{w}"
    rows = [compare("high", f"{100 * q:g}% quantile, {w} days", window=w, q=q) for q in PROTOCOL["sensitivity"]["quantiles"]]
elif part == "fixed":
    rows = [compare(f"high{v}", f"above {v}") for v in PROTOCOL["sensitivity"]["fixed"]]
elif part == "periods":
    days = md.days
    for name in ("high", "neg"):
        v = positions(VAL)
        rows += [compare(name, f"{name}: validation, Jul-Dec 2024", v[days[v].year == 2024], period=VAL), compare(name, f"{name}: validation, 2025", v[days[v].year == 2025], period=VAL)]
        for lab, months in (("Jan-Mar", (1, 2, 3)), ("Apr-Jun", (4, 5, 6)), ("Jul-Sep", (7, 8, 9)), ("Oct-Dec", (10, 11, 12))):
            rows.append(compare(name, f"{name}: 2026, {lab}", pos[days[pos].month.isin(months)]))
        rows.append(compare(name, f"{name}: 2026 without clock-change days", pos[~features.dst_mask(days[pos])]))
elif part == "windows":
    for name in ("high", "neg"):
        c = SEL["classifier"][name]["B"]
        base = {k: v for k, v in c.get("params", {}).items() if k != "window_days"}
        for lab, span, kw in (("training from 2024, all base models", "short", {}), ("training from 2020, Chronos-2 and LEAR only", "long", {}), ("last 365 days", "short", {"window_days": 365}), ("last 730 days, Chronos-2 and LEAR only", "long", {"window_days": 730})):
            rows.append(compare(name, f"{name}: {lab}", cfg={"span": span, "kind": c["kind"], "params": {**base, **kw}}))
t = pd.DataFrame(rows).round(4)
t.to_csv(METRICS / f"robustness_{tag}.csv", index=False)
print(t.to_string(index=False))
registry.log(f"E09-robustness-{tag}", "RQ7", "H1, H1n", setting="B", model=SEL["classifier"], period=EVAL, inference="B=300", outputs=[f"metrics/robustness_{tag}.csv"])
