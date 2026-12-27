"""Applies the selection rule of configs/protocol.yaml to the validation tables and writes configs/selected.yaml. No 2026 input."""
import ast
import json

import pandas as pd
import yaml

from extreme.paths import HERE, METRICS
from extreme.setup import ORDER, PROTOCOL

GRID = [(k, p) for k in ORDER for p in PROTOCOL["grid"][k]]
SPANS = ["long", "short"]                                      # the last tie-breaker prefers the long span
METRIC, TIE = "AP", 0.01


def read(event, setting):
    f = {s: METRICS / f"validation_{event}_{setting}_{s}.csv" for s in SPANS}
    d = [pd.read_csv(p).assign(span=s) for s, p in f.items() if p.exists()]
    d = pd.concat(d, ignore_index=True)
    d["note"] = d.note.fillna("") if "note" in d else ""
    d["params"] = d.params.map(lambda v: ast.literal_eval(v) if isinstance(v, str) else {})
    return d


def pick(d):
    """Within 0.01 of the best: simplest family, then the earlier grid entry, then the long span."""
    c = d[d[METRIC] >= d[METRIC].max() - TIE]
    rank = c.apply(lambda r: (GRID.index((r.kind, r.params)), SPANS.index(r.span)), axis=1)
    r = c.loc[rank.sort_values().index[0]]
    return {"kind": r.kind, "params": r.params, "span": r.span, "validation_AP": round(float(r[METRIC]), 4)}


out = {"classifier": {}, "baseline": {}, "regime_detectors": {}, "control_ABC": {}, "families": {}}
for e in ("high", "neg", "high200"):
    for s in ("B", "A", "W"):
        try:
            d = read(e, s)
        except ValueError:
            continue
        fit, direct = d[(d.kind != "direct") & (d.note == "")], d[d.kind == "direct"].sort_values(METRIC, ascending=False)
        out["classifier"].setdefault(e, {})[s] = pick(fit)
        out["baseline"].setdefault(e, {})[s] = str(direct.model.iloc[0])
        if s == "B":
            short = fit[fit.span == "short"]
            out["regime_detectors"][e] = pick(short)
            out["control_ABC"][e] = pick(d[d.note == "ABC"])
            best = short.sort_values(METRIC, ascending=False).drop_duplicates("kind")
            out["families"][e] = {r.kind: r.params for r in best.itertuples()}
f = METRICS / "failures_validation.csv"
if f.exists():
    t = pd.read_csv(f).sort_values("AP", ascending=False)
    out["failure_classifier"] = str(t[t.score.isin(["classifier (logit_l2)", "classifier (lgbm)"])].score.iloc[0])
    out["failure_baseline"] = str(t[~t.score.str.startswith(("classifier", "P("))].score.iloc[0])
(HERE / "configs" / "selected.yaml").write_text("# Written by scripts/17_select.py from the validation period (July 2024 - December 2025) only.\n" + yaml.safe_dump(json.loads(json.dumps(out)), sort_keys=False))
print((HERE / "configs" / "selected.yaml").read_text())
