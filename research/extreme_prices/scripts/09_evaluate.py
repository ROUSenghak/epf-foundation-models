"""The 2026 evaluation with the choices frozen in configs/selected.yaml, and the planned hypothesis tests.

    python 09_evaluate.py detect high B      # detection tables for one event and setting (also: neg, high200 / A, W)
    python 09_evaluate.py timing             # strict, weather and retrospective information with the same model
    python 09_evaluate.py tests              # the eight planned tests with Holm correction (after 04, 06, 07, 08 'evaluation')
"""
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from extreme import evaluate as ev
from extreme import events, models, registry, stats
from extreme.paths import METRICS, PRED
from extreme.setup import (BUDGET, EVAL, VAL, best_detector, detector, direct_scores, event, forecast, market, positions, selected)

md, pos, vpos = market(), positions(EVAL), positions(VAL)
SEL = selected()


def alerts_table(y, score, cut, u, sign=1):
    """Hour, day and episode view of the alerts `score >= cut` on the evaluation days."""
    a = score[pos] >= cut
    yy = y[pos].astype(bool)
    c = ev.confusion(yy.ravel(), a.ravel())
    e = events.episodes(yy, md.price[pos], md.days[pos], u[pos])
    f = a.ravel()
    hit = np.array([f[i:j + 1].any() for i, j in zip(e["first"], e["last"])], bool) if len(e) else np.array([], bool)
    top = e.severity.rank(ascending=False) <= 10
    return {**c, "alert_hours": int(a.sum()), "false_alarm_h_per_30d": c["FP"] / len(pos) * 30, "false_alarm_days_per_30d": (a.any(1) & ~yy.any(1)).sum() / len(pos) * 30,
            "days_detected": f"{(a & yy).any(1).sum()}/{yy.any(1).sum()}", "episodes_detected": f"{hit.sum()}/{len(e)}", "ten_most_severe": f"{hit[top].sum()}/{int(top.sum())}"}


def detect(name, setting):
    y, u, _ = event(name)
    c = SEL["classifier"][name][setting]
    both = lambda kind, span, **kw: np.where(np.arange(len(y))[:, None] < pos[0], detector(name, setting, span, kind, **kw), detector(name, setting, span, kind, first=EVAL[0], last=EVAL[1], **kw))
    S, raw = direct_scores(name, setting), set(direct_scores(name, setting))
    S["CLASSIFIER (selected)"] = both(c["kind"], c["span"], **c.get("params", {}))
    S["CLASSIFIER, recalibrated"] = models.recalibrate(S["CLASSIFIER (selected)"], y, md.days, "2025-01-01", EVAL[1])
    start = "2024-01-01" if c["span"] == "short" else "2020-01-01"
    S["best direct score, isotonic"] = models.isotonic_probability(direct_scores(name, setting)[SEL["baseline"][name][setting]], y, md.days, "2025-01-01", EVAL[1], start)
    for kind, kw in SEL["families"][name].items():
        S[f"{kind} ({c['span']})"] = both(kind, c["span"], **kw)
    yy, rows, ops = y[pos].ravel(), [], []
    for k, s in S.items():
        r = {"score": k, **ev.ranking_scores(yy, s[pos].ravel(), len(pos), BUDGET)}
        if k not in raw:
            r |= {**ev.probability_scores(yy, s[pos].ravel()), **ev.brier_parts(yy, s[pos].ravel())}
        elif k.endswith(": probability"):
            r |= {**ev.probability_scores(yy, s[pos].ravel()), **ev.brier_parts(yy, s[pos].ravel())}
        rows.append(r)
        # operating point fixed in advance: the cut-off that used up the false-alarm budget in the validation period
        v = vpos[np.isfinite(s[vpos]).all(1)]
        cut = ev.recall_at_budget(y[v].ravel(), s[v].ravel(), BUDGET, len(v))[1]
        ops.append({"score": k, "rule": "cut-off from validation", **alerts_table(y, s, cut, u)})
        if k.endswith(": point"):
            ops.append({"score": k, "rule": "forecast beyond the limit", **alerts_table(y, s, 0.0, u)})
    # climatology: how often this hour of the day was extreme in the past 365 days
    clim = np.stack([np.nanmean(y[max(0, d - 365):d], 0) if d else np.zeros(24) for d in range(len(y))])
    persist = np.r_[y[:1], y[:-1]]
    for k, s in {"past frequency at this hour": clim, "same hour yesterday": np.nan_to_num(persist)}.items():
        rows.append({"score": k, **ev.ranking_scores(yy, s[pos].ravel(), len(pos), BUDGET), **ev.probability_scores(yy, s[pos].ravel())})
    t, o = pd.DataFrame(rows).sort_values("AP", ascending=False).round(4), pd.DataFrame(ops).round(3)
    t.to_csv(METRICS / f"detection_{name}_{setting}.csv", index=False)
    o.to_csv(METRICS / f"alerts_{name}_{setting}.csv", index=False)
    np.savez_compressed(PRED / f"detection_{name}_{setting}.npz", y=y[np.r_[vpos, pos]], days=md.days[np.r_[vpos, pos]].astype("int64"), **{k: s[np.r_[vpos, pos]].astype(np.float32) for k, s in S.items()})
    print(f"\n#### {name} {setting}, 2026: {int(yy.sum())} event hours\n{t[['score', 'AP', 'recall_at_budget', 'ROC_AUC', 'brier_skill', 'log_loss', 'cal_slope', 'mean_p']].to_string(index=False)}")
    print(o[["score", "rule", "precision", "recall", "F1", "F2", "MCC", "alert_hours", "false_alarm_h_per_30d", "days_detected", "episodes_detected", "ten_most_severe"]].to_string(index=False))
    registry.log(f"E02-detect-{name}-{setting}", "RQ3", "H1/H1n", setting=setting, model=c, period=EVAL, outputs=[f"metrics/detection_{name}_{setting}.csv", f"metrics/alerts_{name}_{setting}.csv"])


def arm(name, groups):
    """The two arms of H2, each with the settings that were best for its own inputs on validation."""
    c = SEL["regime_detectors" if groups == "ABCDE" else "control_ABC"][name]
    return detector(name, "B", "short", c["kind"], groups, *EVAL, **c.get("params", {}))[pos]


def timing():
    """One model (Chronos-2), one classifier recipe, three information sets: what does the late wind + solar forecast buy?"""
    rows, keep = [], {}
    for name in ("high", "neg"):
        c, y = SEL["classifier"][name]["B"], event(name)[0]
        kw = {k: v for k, v in c.get("params", {}).items() if k != "window_days"}
        for s, lab in (("A", "strict"), ("W", "strict + weather"), ("B", "retrospective")):
            m = "chronos" if s == "B" else f"chronos_{s}"
            for kind, v in (("direct", direct_scores(name, s)[f"{m}: probability"]), ("classifier", detector(name, s, "one", c["kind"], first=EVAL[0], last=EVAL[1], train_from="2020-01-01", **kw))):
                keep[name, s, kind] = v[pos]
                rows.append({"event": name, "information": lab, "score": kind, **ev.ranking_scores(y[pos].ravel(), v[pos].ravel(), len(pos), BUDGET), **ev.probability_scores(y[pos].ravel(), v[pos].ravel()),
                             "MAE of Chronos-2": np.abs(forecast(m)[0] - md.price)[pos].mean()})
    t = pd.DataFrame(rows).round(4)
    t.to_csv(METRICS / "information_timing.csv", index=False)
    print(t[["event", "information", "score", "AP", "recall_at_budget", "brier_skill", "log_loss", "MAE of Chronos-2"]].to_string(index=False))
    d = []
    for name in ("high", "neg"):
        y = event(name)[0][pos]
        for kind in ("direct", "classifier"):
            for a, b in (("W", "A"), ("B", "W"), ("B", "A")):
                r = stats.paired_bootstrap(ev.ap, y, keep[name, a, kind], keep[name, b, kind], B=500)
                d.append({"event": name, "score": kind, "comparison": f"{a} - {b}", "diff": r["diff"], "low": r["low"], "high": r["high"]})
    d = pd.DataFrame(d).round(4)
    d.to_csv(METRICS / "information_timing_differences.csv", index=False)
    print(d.to_string(index=False))
    registry.log("E11-timing", "RQ3, information", "the late wind + solar forecast carries much of the detection skill", setting="A, W, B with the same single base model", model=SEL["classifier"], period=EVAL,
                 outputs=["metrics/information_timing.csv", "metrics/information_timing_differences.csv"])


def tests():
    J = []
    P = md.price[pos]
    for tag, name in (("H1", "high"), ("H1n", "neg")):
        y = event(name)[0][pos]
        for s in ("B", "A"):
            J.append((tag if s == "B" else tag + " (strict)", f"{name}: classifier against '{SEL['baseline'][name][s]}'", "AP", ev.ap, y,
                      best_detector(name, s, *EVAL)[pos], direct_scores(name, s)[SEL["baseline"][name][s]][pos]))
    for tag, name in (("H2", "high"), ("H2n", "neg")):
        J.append((tag, f"{name}: groups ABCDE against ABC", "AP", ev.ap, event(name)[0][pos], arm(name, "ABCDE"), arm(name, "ABC")))
    y = event("high")[0][pos]
    g, e = (np.load(PRED / f"evt_high_width_{k}_evaluation.npy").astype(float) for k in ("gpd", "empirical"))
    J.append(("H3", "high: Pareto against empirical residual tail", "log loss, sign reversed", lambda y, p: -ev.log_loss(y, p), y, g, e))
    z = np.load(PRED / "regime_forecasts_evaluation.npz")
    mae = lambda y, f: -np.abs(y - f).mean()
    J.append(("H4", "soft regime mixture against the mix", "MAE, sign reversed", mae, P, z["soft"].astype(float), z["mix"].astype(float)))
    f = np.load(PRED / "failures_evaluation.npz")
    J.append(("H5", f"large errors: {SEL['failure_classifier']} against {SEL['failure_baseline']}", "AP", ev.ap, f["y"], f[SEL["failure_classifier"]].astype(float), f[SEL["failure_baseline"]].astype(float)))
    b = pd.read_csv(METRICS / "battery_daily_evaluation.csv", index_col=0)
    J.append(("H6", "battery: soft regime mixture against the mix", "EUR per day", lambda y, p: p.mean(), P[:, :1] * 0, b[["soft"]].to_numpy(), b[["mix"]].to_numpy()))
    run = lambda j, block: stats.paired_bootstrap(*j[3:], block=block)
    blocks = [7, 3, 14, 28]
    R = Parallel(n_jobs=6, prefer="threads")(delayed(run)(j, k) for j in J for k in blocks)
    rows = []
    for i, j in enumerate(J):
        r = dict(zip(blocks, R[4 * i:4 * i + 4]))
        rows.append({"id": j[0], "comparison": j[1], "measure": j[2], "A": j[3](j[4].ravel(), j[5].ravel()), "B": j[3](j[4].ravel(), j[6].ravel()), "diff": r[7]["diff"], "low": r[7]["low"], "high": r[7]["high"],
                     "p": r[7]["p"], **{f"interval, blocks of {k}": f"[{r[k]['low']:.4f}, {r[k]['high']:.4f}]" for k in blocks[1:]}})
    t = pd.DataFrame(rows)
    main = ~t.id.str.contains("strict")
    t.loc[main, "p_holm"] = stats.holm(t.loc[main, "p"])
    t["supported"] = np.where(main, (t["diff"] > 0) & (t.low > 0) & (t.p_holm < 0.05), (t["diff"] > 0) & (t.low > 0))
    t.round(5).to_csv(METRICS / "hypothesis_tests.csv", index=False)
    print(t.round(4).drop(columns=[c for c in t if c.startswith("interval")]).to_string(index=False))
    sec = []
    for name in ("high", "neg"):
        y = event(name)[0]
        iso = models.isotonic_probability(direct_scores(name, "B")[SEL["baseline"][name]["B"]], y, md.days, *EVAL, "2024-01-01")[pos]
        for lab, a, b in ((f"{name}: classifier against isotonic direct score", best_detector(name, "B", *EVAL)[pos], iso), (f"{name}: ABCDE against ABC", arm(name, "ABCDE"), arm(name, "ABC"))):
            for m, fn in (("Brier, sign reversed", lambda y, p: -ev.brier(y, p)), ("log loss, sign reversed", lambda y, p: -ev.log_loss(y, p)), ("ROC-AUC", lambda y, p: roc_auc_score(y, p))):
                r = stats.paired_bootstrap(fn, y[pos], a, b, B=300)
                sec.append({"comparison": lab, "measure": m, "A": fn(y[pos].ravel(), a.ravel()), "B": fn(y[pos].ravel(), b.ravel()), "diff": r["diff"], "low": r["low"], "high": r["high"]})
    sec = pd.DataFrame(sec).round(5)
    sec.to_csv(METRICS / "secondary_measures.csv", index=False)
    print(sec.to_string(index=False))
    registry.log("E08-tests", "RQ7", "H1-H6", period=EVAL, inference="circular block bootstrap of days, 7-day blocks, B=1000, Holm", outputs=["metrics/hypothesis_tests.csv"])


if __name__ == "__main__":
    {"tests": tests, "timing": timing}[sys.argv[1]]() if sys.argv[1] != "detect" else detect(*sys.argv[2:4])
