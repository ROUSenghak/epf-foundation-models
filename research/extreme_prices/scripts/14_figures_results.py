"""Figures 7-20: tail models, uncertainty, detection, regimes, failures and battery. Everything is read from saved predictions.

    python 14_figures_results.py            # all
    python 14_figures_results.py 9 12       # only some
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as st
from sklearn.metrics import precision_recall_curve

from extreme import evaluate as ev
from extreme import evt, stats
from extreme.paths import METRICS, PRED, TABLES
from extreme.setup import BUDGET, EVAL, event, forecast, market, positions, selected
from extreme.style import COLOR, HIGH, INK, MUTED, NEG, save

md, pos, SEL = market(), positions(EVAL), selected()
P, days, year = md.price, md.days, md.days.year.to_numpy()
mix, q = forecast("mix")
width, disagree = q[..., 8] - q[..., 0], np.abs(forecast("tabpfn")[0] - forecast("chronos")[0])
EVC = {"high": (HIGH, "High prices"), "neg": (NEG, "Negative prices")}
FIG = {}
fig_ = lambda n: lambda f: FIG.setdefault(n, f)


def detection(name, setting="B"):
    z = np.load(PRED / f"detection_{name}_{setting}.npz")
    keep = pd.DatetimeIndex(z["days"].astype(f"datetime64[{days.unit}]")) >= EVAL[0]
    return {k: z[k][keep].astype(float) for k in z.files if k != "days"}


@fig_(7)
def evt_diagnostics():
    p0 = positions(("2024-01-01", "2025-12-31"))
    z = ((P - mix) / (np.maximum(width, 2) / evt.Z80))[p0].ravel()
    x = P[md.positions("2023-01-01", "2025-12-31")].ravel()
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 6))
    for r, (v, lab, unit) in enumerate(((x, "Price, 2023–2025", "€/MWh"), (z, "Error / range, 2024–2025", "standardised"))):
        th = np.quantile(v, np.linspace(0.90, 0.995, 25))
        m = evt.mean_residual_life(v, th)
        axs[r, 0].fill_between(m[:, 0], m[:, 1] - 1.96 * m[:, 2], m[:, 1] + 1.96 * m[:, 2], color="#e9e1f1")
        axs[r, 0].plot(m[:, 0], m[:, 1], color=COLOR["mix"])
        axs[r, 0].set(title=f"{lab}: mean excess", xlabel=f"Limit u ({unit})", ylabel="Mean of (x − u) above u")
        xi = []
        for u in th[::2]:
            at, c, _ = evt.decluster(v, u, 24)
            xi.append((u, evt.fit_gpd(v[at] - u)[0], *np.quantile(evt.bootstrap_gpd(v[at] - u, c, 40)[:, 0], [0.025, 0.975])))
        xi = np.array(xi)
        axs[r, 1].fill_between(xi[:, 0], xi[:, 2], xi[:, 3], color="#e9e1f1")
        axs[r, 1].plot(xi[:, 0], xi[:, 1], color=COLOR["mix"])
        axs[r, 1].axhline(0, color="#555555", lw=0.6)
        axs[r, 1].set(title="Tail shape ξ for each limit", xlabel=f"Limit u ({unit})", ylabel="ξ (0 = exponential tail)")
        u = np.quantile(v, 0.95)
        e = np.sort(v[v > u] - u)
        k, s = evt.fit_gpd(e)
        g = st.genpareto.ppf((np.arange(1, len(e) + 1) - 0.5) / len(e), k, 0, s)
        axs[r, 2].plot(g + u, e + u, "o", ms=3, color=COLOR["mix"], alpha=0.6, mew=0)
        lim = [u, max(g.max(), e.max()) + u]
        axs[r, 2].plot(lim, lim, color="#555555", lw=0.8)
        axs[r, 2].set(title="Fitted against observed quantiles", xlabel=f"Generalised Pareto ({unit})", ylabel=f"Observed ({unit})")
    save(fig, "07_evt_diagnostics", "Bands: 95%, pointwise. The mean-excess band ignores dependence; the band for ξ resamples clusters separated by 24 h.", boxes=axs)


@fig_(8)
def uncertainty():
    p0 = positions(("2024-07-01", EVAL[1]))
    err, yh = np.abs(P - mix)[p0], event("high")[0][p0]
    S = {"Width of the 80% range": width[p0], "Disagreement between the two models": disagree[p0]}
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.5))
    idx = stats.block_days(len(p0), 7, 300)
    for (k, s), mk, c in zip(S.items(), "Ds", (COLOR["mix"], "#555555")):
        b = np.ceil(10 * st.rankdata(s).reshape(s.shape) / s.size).astype(int)
        for ax, v, f in ((axs[0], err, 1), (axs[1], yh, 100)):
            est = [f * v[b == j].mean() for j in range(1, 11)]
            bs = np.array([[f * (v[i][b[i] == j].mean() if (b[i] == j).any() else np.nan) for j in range(1, 11)] for i in idx])
            lo, hi = np.nanpercentile(bs, [2.5, 97.5], 0)
            ax.errorbar(np.arange(1, 11) + (0.12 if mk == "s" else -0.12), est, [est - lo, hi - est], fmt=mk, ms=4.5, color=c, lw=1, label=k)
    axs[0].set(title="Error of the mix", xlabel="Tenth of hours, low to high", ylabel="Mean absolute error (€/MWh)", xticks=range(1, 11))
    axs[1].set(title="Share of high-price hours", xlabel="Tenth of hours, low to high", ylabel="High hours (%)", xticks=range(1, 11))
    axs[0].legend(loc="upper left")
    # does width add anything once the forecast itself is known? hours grouped by distance to the limit
    u = event("high")[1][p0][:, None]
    d = ((mix[p0] - u) / u * 100)
    med = np.median(width[p0])
    bins = [-60, -40, -30, -20, -10, 0, 40]
    for lab, m, ls, mk in (("wider than usual", width[p0] > med, "-", "o"), ("narrower than usual", width[p0] <= med, "--", "s")):
        r = [100 * yh[m & (d >= a) & (d < b)].mean() if (m & (d >= a) & (d < b)).sum() >= 20 else np.nan for a, b in zip(bins, bins[1:])]
        axs[2].plot(range(len(r)), r, ls, marker=mk, ms=4.5, color=COLOR["mix"], label=lab)
    axs[2].set(title="At the same distance to the limit", xlabel="Forecast against the limit (%)", ylabel="High hours (%)", xticks=range(6), xticklabels=[f"{a} to {b}" for a, b in zip(bins, bins[1:])])
    axs[2].tick_params(axis="x", labelsize=7)
    axs[2].legend(title="80% range")
    save(fig, "08_uncertainty_and_disagreement", "July 2024 – December 2026, hours. Bars: 95% intervals, resampling weeks. Groups under 20 hours are left out.", boxes=[axs[:2], axs[2:]])


@fig_(9)
def precision_recall():
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.8))
    for ax, (name, (c, t)) in zip(axs, EVC.items()):
        D = detection(name)
        y = D["y"].ravel()
        L = {"CLASSIFIER (selected)": (INK, "Trained classifier", 2), "mix: range": (COLOR["mix"], "Mix, limit within its range", 1.5), "mix: point": (COLOR["mix"], "Mix, forecast − limit", 1), "lear: point": (COLOR["lear"], "LEAR, forecast − limit", 1.2), "naive: point": (COLOR["naive"], "Copy of a past day", 1)}
        for k, (col, lab, lw) in L.items():
            pr, rc, _ = precision_recall_curve(y, D[k].ravel())
            ax.plot(rc, pr, color=col, lw=lw, ls="--" if k == "mix: point" else "-", label=f"{lab} ({ev.ap(y, D[k].ravel()):.2f})")
        r = np.linspace(0.01, 1, 200)
        tp = r * y.sum()
        ax.plot(r, tp / (tp + BUDGET * len(pos) / 30), color="#999999", lw=0.9, ls=":")
        ax.text(0.985, 1.0 * y.sum() / (y.sum() + BUDGET * len(pos) / 30) + 0.01, "10 false hours\nper 30 days", fontsize=7, color=MUTED, ha="right", va="bottom")
        ax.axhline(y.mean(), color="#cccccc", lw=0.9)
        ax.set(title=f"{t}, 2026 ({int(y.sum())} hours)", xlabel="Share of extreme hours found (recall)", ylabel="Share of alerts that are right (precision)", xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=2, title="Average precision in brackets", title_fontsize=8, fontsize=7.8)
    save(fig, "09_precision_recall", "Retrospective setting: the wind and solar forecast is published after the auction. Grey line: share of extreme hours.")


@fig_(10)
def calibration():
    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (name, (c, t)) in zip(axs, EVC.items()):
        D = detection(name)
        S = {"Trained classifier": (D["CLASSIFIER (selected)"], INK, "o"), "Mix + Pareto residual tail": (np.load(PRED / f"evt_{name}_width_gpd_evaluation.npy").astype(float), COLOR["mix"], "s")}
        for k, (p, col, mk) in S.items():
            r = ev.reliability(D["y"].ravel(), p.ravel())
            r = r[r.p > 0.001]
            idx = stats.block_days(len(pos), 7, 300)
            edges = (0, .002, .01, .03, .1, .2, .4, .6, .8, 1.0001)
            kk = np.clip(np.digitize(p, edges) - 1, 0, 8)
            band = {b: np.nanpercentile([D["y"][i][kk[i] == b].mean() if (kk[i] == b).any() else np.nan for i in idx], [2.5, 97.5]) for b in r.index}
            lo, hi = np.array([band[b] for b in r.index]).T
            ax.errorbar(r.p, r.y, [np.maximum(r.y - lo, 0), np.maximum(hi - r.y, 0)], fmt=mk + "-", ms=4.5, color=col, lw=1.1, elinewidth=0.8, label=k)
        ax.plot([0, 1], [0, 1], color="#999999", lw=0.9, ls=":")
        ax.set(title=f"{t}, 2026", xlabel="Predicted probability", ylabel="Observed share", xlim=(0, 1), ylim=(0, 1))
        ax.legend(loc="upper left")
    save(fig, "10_calibration", "Bars: 95% intervals, resampling weeks. On the dotted line, probabilities are exactly right.")


@fig_(11)
def ablation():
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.1), sharey=True)
    lab = {"A": "Prices and calendar", "B": "Demand, wind and solar", "C": "Point forecasts", "D": "Uncertainty, recent errors", "E": "Disagreement", "AB": "A + B", "ABDE": "A + B + D + E (no point forecast)", "ABC": "A + B + C",
           "ABCD": "A + B + C + D", "ABCE": "A + B + C + E", "ABCDE": "All"}
    for ax, name in zip(axs, EVC):
        k = SEL["regime_detectors"][name]["kind"]
        v, e = (pd.read_csv(METRICS / f"ablation_{name}_{k}_{f}.csv").set_index("groups").AP for f in ("validation", "evaluation"))
        for i, g in enumerate(lab):
            ax.plot([v[g], e[g]], [i, i], color="#cccccc", lw=1.2, zorder=1)
        ax.plot(v[list(lab)], range(len(lab)), "o", mfc="white", mec=EVC[name][0], ms=6, label="Validation, Jul 2024 – 2025")
        ax.plot(e[list(lab)], range(len(lab)), "o", color=EVC[name][0], ms=6, label="2026")
        ax.set(title=EVC[name][1], xlabel="Average precision", xlim=(0, 1), yticks=range(len(lab)), yticklabels=[f"{g}  {t}" if len(g) == 1 else t for g, t in lab.items()])
        ax.legend(loc="lower left")
    axs[0].invert_yaxis()
    save(fig, "11_ablation")


NAMES = {"H1": "H1  High prices: classifier − best direct score", "H1 (strict)": "       the same, strict information", "H1n": "H1n  Negative prices: classifier − best direct score", "H1n (strict)": "       the same, strict information",
         "H2": "H2  High prices: adding uncertainty and disagreement", "H2n": "H2n  Negative prices: adding uncertainty and disagreement", "H5": "H5  Large errors: classifier − width of the range"}


@fig_(12)
def hypotheses():
    t = pd.read_csv(METRICS / "hypothesis_tests.csv")
    a = t[t.measure == "AP"].iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.axvline(0, color="#555555", lw=0.8)
    for i, r in a.iterrows():
        c = INK if r.low > 0 or r.high < 0 else "#9a9a9a"
        ax.plot([r.low, r.high], [i, i], color=c, lw=1.6)
        ax.plot(r["diff"], i, "o", color=c, ms=6)
    ax.set(title="Gain in average precision on 2026", xlabel="Difference, with 95% interval from resampling weeks", yticks=range(len(a)), yticklabels=[NAMES[i] for i in a.id])
    ax.grid(axis="y", visible=False)
    save(fig, "12_hypothesis_tests", "Dark: the interval excludes zero (before correction for several tests; after it, none does).")


@fig_(13)
def regimes():
    t = pd.read_csv(METRICS / "regimes_evaluation.csv").set_index("model")
    v = pd.read_csv(METRICS / "regimes_validation.csv").set_index("model")
    names = {"soft": "Regimes, weighted by probability", "hard": "Regimes, most likely one", "median": "Regimes, median of the mixture", "direct correction": "Correction without regimes", "oracle": "True regime known (not a forecast)"}
    fig, axs = plt.subplots(1, 4, figsize=(11, 3.2), sharey=True)
    for ax, (c, l) in zip(axs, (("MAE", "All hours"), ("MAE normal", "Normal hours"), ("MAE high", "High hours"), ("MAE negative", "Negative hours"))):
        for i, k in enumerate(names):
            col = "#b0b0b0" if k == "oracle" else COLOR["mix"]
            for s, y, f in ((v, i - 0.13, "white"), (t, i + 0.13, col)):
                ax.plot(100 * (s.loc[k, c] / s.loc["mix", c] - 1), y, "o", mfc=f, mec=col, ms=6, label={"white": "Validation"}.get(f, "2026") if i == 0 else None)
        ax.axvline(0, color="#555555", lw=0.8)
        ax.set(title=l, xlabel="Change in error against the mix (%)", yticks=range(len(names)), yticklabels=names.values())
        ax.margins(x=0.15)
    axs[0].invert_yaxis()
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2)
    save(fig, "13_regime_forecasts", "Left of zero = smaller mean absolute error than the 50/50 mix.", boxes=[axs])


@fig_(14)
def risk_coverage():
    t = pd.read_csv(METRICS / "risk_coverage_evaluation.csv")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    L = {"width of the 80% range": (COLOR["mix"], "-", "Width of the 80% range"), "disagreement": ("#555555", "--", "Disagreement"), SEL["failure_classifier"]: (INK, "-", "Trained failure classifier"), "forecast level": (COLOR["dnn"], "-", "Forecast price"), "perfect knowledge": ("#bbbbbb", ":", "Perfect knowledge")}
    for ax, unit in zip(axs, ("hour", "day")):
        for k, (c, ls, l) in L.items():
            g = t[(t.score == k) & (t.unit == unit)]
            ax.plot(100 * g.coverage, g["MAE kept"], color=c, ls=ls, label=l)
        ax.set(title=f"Skipping the most doubtful {unit}s", xlabel=f"Share of {unit}s still forecast (%)", ylabel="Mean absolute error (€/MWh)", ylim=(0, None))
        ax.invert_xaxis()
    axs[0].legend(loc="lower left")
    save(fig, "14_risk_coverage", "Forecast: 50/50 mix, 2026.")


@fig_(15)
def battery_fig():
    t = pd.read_csv(METRICS / "battery_evaluation.csv")
    b = t[t.assumption == "base"].sort_values("EUR per day")
    names = {"soft": "Regime mixture", "median": "Regime mixture, median", "direct correction": "Correction without regimes", "mix": "Mix", "lear": "LEAR", "dnn": "DNN", "chronos": "Chronos-2", "tabpfn": "TabPFN-2", "naive": "Copy of a past day", "perfect foresight": "Perfect foresight", "average day (last 28 days)": "Average of the last 28 days"}
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4), width_ratios=[1.25, 1])
    axs[0].barh(range(len(b)), b["EUR per day"], 0.62, color=["#bbbbbb" if f == "perfect foresight" else COLOR["mix"] if f in ("mix", "soft") else "#8d9db0" for f in b.forecast])
    for i, (v, c) in enumerate(zip(b["EUR per day"], b["capture %"])):
        axs[0].text(v + 2, i, f"{c:.1f}%", va="center", fontsize=8, color=MUTED)
    axs[0].set(title="Profit of a 1 MW / 2 MWh battery, 2026", xlabel="€ per day (label: share of perfect foresight)", yticks=range(len(b)), yticklabels=[names.get(f, f) for f in b.forecast], xlim=(0, b["EUR per day"].max() * 1.14))
    axs[0].grid(axis="y", visible=False)
    s = t.pivot(index="assumption", columns="forecast", values="capture %")
    order = ["base", "no wear cost", "wear 15 EUR/MWh", "efficiency 80%", "1 MWh", "4 MWh", "2 cycles"]
    for k, c, mk in (("average day (last 28 days)", COLOR["naive"], "v"), ("lear", COLOR["lear"], "^"), ("mix", COLOR["mix"], "o"), ("soft", INK, "x")):
        axs[1].plot(s.loc[order, k], range(7), mk, color=c, ms=6, label=names.get(k, k))
    axs[1].set(title="Under other assumptions", xlabel="Share of perfect foresight (%)", yticks=range(7), yticklabels=["Base case", "No wear cost", "Wear 15 €/MWh", "Efficiency 80%", "1 MWh", "4 MWh", "2 cycles per day"])
    axs[1].invert_yaxis()
    axs[1].legend(loc="upper center", bbox_to_anchor=(0.45, -0.18), ncols=4, columnspacing=1.0, handletextpad=0.2, fontsize=7.8)
    save(fig, "15_battery", "Simulation: one battery that does not move prices, no fees or limits beyond those stated.")


@fig_(16)
def robustness():
    d = pd.concat([pd.read_csv(METRICS / f"robustness_definitions_{w}.csv") for w in (30, 90, 180, 365)] + [pd.read_csv(METRICS / "robustness_fixed.csv")])
    p, w = pd.read_csv(METRICS / "robustness_periods.csv"), pd.read_csv(METRICS / "robustness_windows.csv")
    fig, axs = plt.subplots(1, 3, figsize=(12, 5.2))
    for ax, (t, l) in zip(axs, ((d, "Other definitions of 'high'"), (p, "Other periods"), (w, "Other training data"))):
        t = t.dropna(subset=["diff"]).iloc[::-1]
        for i, r in enumerate(t.itertuples()):
            c = NEG if r.case.startswith("neg") else HIGH
            ax.plot([r.low, r.high], [i, i], color=c, lw=1.2, alpha=0.6)
            ax.plot(r.diff, i, "o", color=c, ms=4.5)
        ax.axvline(0, color="#555555", lw=0.8)
        ax.set(title=l, xlabel="Classifier − direct score (AP)", yticks=range(len(t)), yticklabels=[f"{r.case.replace('high: ', '').replace('neg: ', '')} ({int(r.events)} h)" for r in t.itertuples()])
        ax.tick_params(axis="y", labelsize=7.5)
        ax.grid(axis="y", visible=False)
    axs[1].plot([], [], "o", color=HIGH, label="High")
    axs[1].plot([], [], "o", color=NEG, label="Negative")
    axs[1].legend(loc="best")
    save(fig, "16_robustness", "Lines: 95% intervals from resampling weeks. h = event hours.")


@fig_(17)
def cases():
    t = pd.read_csv(TABLES / "case_studies.csv")
    t = t[t.day != "none"].replace({"case": {"20 January 2025": "The spike of the earlier study, missed"}})
    fig, axs = plt.subplots(2, 4, figsize=(13, 5.6), sharex=True)
    for ax, r in zip(axs.flat, t.itertuples()):
        d = md.pos(r.day)
        ax.fill_between(range(24), q[d, :, 0], q[d, :, 8], color="#e9e1f1", lw=0, label="80% range of the mix")
        ax.plot(mix[d], color=COLOR["mix"], label="Mix")
        ax.plot(P[d], color=INK, lw=1.6, label="Real price")
        ax.axhline(event("high")[1][d] if "negative" not in r.case else 0, color=HIGH if "negative" not in r.case else NEG, lw=0.9, ls="--", label="Limit for an extreme")
        words, line, lines = r.case.split(), "", []
        for w in words:
            if len(line) + len(w) > 32:
                lines.append(line)
                line = ""
            line = (line + " " + w).strip()
        ax.set_title("\n".join([*lines, line]) if r.case[0].isdigit() else ("\n".join([*lines, line])[0].upper() + "\n".join([*lines, line])[1:]) + f"\n{pd.Timestamp(r.day):%-d %b %Y}", fontsize=8.5)
        ax.set_xticks(range(0, 24, 6))
    for ax in axs.flat[len(t):]:
        ax.axis("off")
    axs.flat[-1].legend(*axs[0, 0].get_legend_handles_labels(), loc="center", fontsize=10)
    axs[0, 3].tick_params(labelbottom=True)
    for ax in axs[1]:
        ax.set_xlabel("Delivery hour")
    for ax in axs[:, 0]:
        ax.set_ylabel("Price (€/MWh)")
    save(fig, "17_case_studies", "Days picked by rule (scripts/13_cases.py). Each panel has its own price scale.")


MODEL = {"chronos": "Chronos-2", "tabpfn": "TabPFN-2", "lear": "LEAR", "dnn": "DNN"}
WORDS = {"margin": "{}: forecast − limit", "day_max": "{}: highest hour of the day", "day_min": "{}: lowest hour of the day", "p_above": "{}: P(above the limit)", "exceed": "{}: limit within its range",
         "q01_margin": "{}: 1% quantile − limit", "q99_margin": "{}: 99% quantile − limit", "width": "{}: width of the range", "up": "{}: upper half of the range", "mae_7d": "{}: error, last 7 days", "bias_7d": "{}: bias, last 7 days"}
PLAIN = {"residual_change_d1": "Residual demand, change to D−1", "residual_load": "Residual demand", "residual_ramp1": "Residual demand, 1-hour ramp", "residual_ramp3": "Residual demand, 3-hour ramp", "renewables": "Wind + solar", "load": "Demand",
         "renewable_share": "Wind + solar / demand", "residual_day_min": "Residual demand, day minimum", "residual_day_max": "Residual demand, day maximum", "residual_rank_90d": "Residual demand, rank in 90 days", "sunday_or_holiday": "Sunday or holiday", "saturday": "Saturday",
         "diff_chronos_lear": "Chronos-2 − LEAR", "absdiff_day_chronos_lear": "|Chronos-2 − LEAR|, day mean"}


def plain(c):
    m, _, k = c.partition("_")
    return PLAIN.get(c) or (WORDS[k].format(MODEL[m]) if m in MODEL and k in WORDS else c)


@fig_(18)
def importance():
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
    for ax, name in zip(axs, EVC):
        t = pd.read_csv(METRICS / f"importance_{name}.csv")
        t = t[~t.input.str.startswith("group")].head(12).iloc[::-1]
        ax.barh(range(len(t)), t["AP lost"], 0.6, xerr=t.sd, color=EVC[name][0], error_kw={"lw": 0.8, "ecolor": "#555555"})
        ax.set(title=EVC[name][1], xlabel="Average precision lost when shuffled", yticks=range(len(t)), yticklabels=[plain(c) for c in t.input])
        ax.grid(axis="y", visible=False)
    save(fig, "18_importance", "2026, one model fitted to the end of 2025. Lines: spread over 3 shuffles. Inputs are strongly correlated, so a low bar does not mean 'useless'.")


@fig_(19)
def strict():
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 5))
    for ax, (name, (c, t)) in zip(axs, EVC.items()):
        for s, ls, lab in (("B", "-", "retrospective"), ("A", "--", "strict, before the auction")):
            D = detection(name, s)
            y = D["y"].ravel()
            for k, col, l in (("CLASSIFIER (selected)", INK, "Classifier"), (SEL["baseline"][name][s], COLOR["mix"], "Direct score")):
                pr, rc, _ = precision_recall_curve(y, D[k].ravel())
                ax.plot(rc, pr, color=col, ls=ls, label=f"{l}, {lab} ({ev.ap(y, D[k].ravel()):.2f})")
        ax.set(title=f"{t}, 2026", xlabel="Share of extreme hours found (recall)", ylabel="Share of alerts that are right (precision)", xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=1, title="Average precision in brackets", title_fontsize=8, fontsize=7.8)
    save(fig, "19_strict_information", "Strict: no wind and solar forecast for the delivery day.")


@fig_(20)
def timing():
    t, d = pd.read_csv(METRICS / "information_timing.csv"), pd.read_csv(METRICS / "information_timing_differences.csv")
    order = ["strict", "strict + weather", "retrospective"]
    ticks = ["Before the auction,\nno wind or solar", "Before the auction,\n+ archived weather", "Late forecast,\nafter the auction"]
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.9), width_ratios=[1, 1, 0.8])
    for ax, (name, (c, title)) in zip(axs, EVC.items()):
        for k, (score, lab, mk, dx) in enumerate((("direct", "Chronos-2, probability read directly", "o", -0.05), ("classifier", "Classifier", "s", 0.05))):
            v = t[(t.event == name) & (t.score == score)].set_index("information").AP[order]
            ax.plot(np.arange(3) + dx, v, mk + "-", color=(c, INK)[k], ms=7, label=lab)
            if k == 0:
                for i, x in enumerate(v):
                    ax.annotate(f"{x:.2f}", (i + dx, x), (-3, 7), textcoords="offset points", ha="right", fontsize=8.5, color=INK)
        ax.set(title=title + ", 2026", ylabel="Average precision", ylim=(0, 1), xlim=(-0.35, 2.35), xticks=range(3), xticklabels=ticks)
        ax.tick_params(axis="x", labelsize=7.5)
        ax.legend(loc="lower right")
    m = t.drop_duplicates("information").set_index("information")["MAE of Chronos-2"][order]
    axs[2].bar(range(3), m, 0.6, color=COLOR["chronos"])
    for i, x in enumerate(m):
        axs[2].text(i, x + 0.3, f"{x:.1f}", ha="center", fontsize=8.5)
    axs[2].set(title="Price forecast of Chronos-2, 2026", ylabel="Mean absolute error (€/MWh)", xticks=range(3), xticklabels=ticks, ylim=(0, m.max() * 1.1))
    axs[2].tick_params(axis="x", labelsize=7)
    axs[2].grid(axis="x", visible=False)
    g = lambda n, k: "{diff:+.2f} [{low:+.2f}, {high:+.2f}]".format(**d[(d.event == n) & (d.score == "direct") & (d.comparison == k)].iloc[0])
    save(fig, "20_information_timing", f"Same model in all three cases. Gain from weather, read directly: high {g('high', 'W - A')}, negative {g('neg', 'W - A')}. Weather: Open-Meteo (CC BY 4.0).", boxes=[axs[:2], axs[2:]])


if __name__ == "__main__":
    for n in [int(a) for a in sys.argv[1:]] or FIG:
        FIG[n]()
        print("figure", n, "done", flush=True)
