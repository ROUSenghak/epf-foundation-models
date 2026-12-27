"""Experiment 5: TabPFN-2 used directly as an event classifier, on CPU, one month per fit, resumable.

Same inputs and months as the short-span classifiers. The context is limited to MAX_ROWS past hours: all events plus a random
draw of the other hours. The probabilities are corrected for that draw (Bayes' rule), which leaves the ranking unchanged.

Step 1 (project environment):  python 12_tabpfn_classifier.py export high
Step 2 (environment with tabpfn==10.5.0): python 12_tabpfn_classifier.py fit high [first month] [stop month]
Step 3 (project environment):  python 12_tabpfn_classifier.py join high
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
WORK = HERE / "results" / "predictions" / "parts" / "tabpfn_clf"
MAX_ROWS, SEED, DEVICE = 2000, 42, "mps"            # "mps" = the GPU inside Apple chips; "cpu" gives the same answer, much slower
cmd, name = sys.argv[1:3]

if cmd == "export":
    from extreme.models import month_starts
    from extreme.setup import EVAL, SHORT, VAL, event, market, table
    WORK.mkdir(parents=True, exist_ok=True)
    md, t = market(), table(name, "B", "short")
    y = event(name)[0]
    np.savez(WORK / f"{name}.npz", x=t.x.to_numpy(np.float32), y=y.ravel(), start=24 * md.pos(SHORT), blocks=np.array(month_starts(md.days, VAL[0], EVAL[1])) * 24)
    print(name, t.x.shape)
elif cmd == "fit":
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    z = np.load(WORK / f"{name}.npz")
    x, y, start, blocks = z["x"], z["y"], int(z["start"]), z["blocks"]
    lo, hi = (int(v) for v in (sys.argv[3:5] or (0, len(blocks))))
    for a, b in blocks[lo:hi]:
        out = WORK / f"{name}_{a}.npy"
        if out.exists():
            continue
        t0, rng = time.time(), np.random.default_rng(SEED)
        tr = np.arange(start, a)
        ev, no = tr[y[tr] == 1], tr[y[tr] == 0]
        ev = ev if len(ev) <= MAX_ROWS // 2 else rng.choice(ev, MAX_ROWS // 2, replace=False)
        keep = rng.choice(no, min(len(no), MAX_ROWS - len(ev)), replace=False)
        idx = np.sort(np.r_[ev, keep])
        m = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device=DEVICE, random_state=SEED, n_estimators=4, ignore_pretraining_limits=True)
        p = m.fit(x[idx], y[idx].astype(int)).predict_proba(x[a:b])[:, 1]
        # odds in the sample -> odds in the full history
        r = (len(ev) / (y[tr] == 1).sum()) / (len(keep) / len(no))
        odds = np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)) / r
        np.save(out, odds / (1 + odds))
        print(name, a // 24, f"{len(idx)} rows, {time.time() - t0:.0f} s", flush=True)
else:
    from extreme import evaluate as ev
    from extreme import registry
    from extreme.paths import METRICS, PRED
    from extreme.setup import BUDGET, EVAL, VAL, event, positions
    import pandas as pd
    z = np.load(WORK / f"{name}.npz")
    p = np.full(len(z["y"]), np.nan)
    for a, b in z["blocks"]:
        f = WORK / f"{name}_{a}.npy"
        if f.exists():
            p[a:b] = np.load(f)
    p, y, rows = p.reshape(-1, 24), event(name)[0], []
    np.save(PRED / f"tabpfn_classifier_{name}.npy", p.astype(np.float32))
    for lab, per in (("validation", VAL), ("evaluation", EVAL)):
        pos = positions(per)
        if np.isfinite(p[pos]).all():
            rows.append({"event": name, "period": lab, **ev.ranking_scores(y[pos].ravel(), p[pos].ravel(), len(pos), BUDGET), **ev.probability_scores(y[pos].ravel(), p[pos].ravel())})
    t = pd.DataFrame(rows).round(4)
    t.to_csv(METRICS / f"tabpfn_classifier_{name}.csv", index=False)
    print(t.to_string(index=False))
    registry.log(f"E04-tabpfn-clf-{name}", "RQ3, experiment 5", "a pretrained tabular classifier matches trained classifiers", setting="B", model="TabPFN-2 classifier", hyperparameters={"max_rows": MAX_ROWS, "n_estimators": 4},
                 outputs=[f"metrics/tabpfn_classifier_{name}.csv"])
