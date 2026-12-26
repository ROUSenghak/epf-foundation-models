"""One figure per stage of the project, for notebooks/00_full_story.ipynb. Uses 2018-2025 only (2026 is the sealed test).

    PYTHONPATH=src python scripts/15_stage_plots.py        # writes results/DE_RECENT/figures/story/7_*.png and 15_*.png to 24_*.png

Every number in a title is computed from the data.
"""
import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LassoLarsIC

from epf import baselines, config, data, forecasts

spec = importlib.util.spec_from_file_location("story", Path(__file__).with_name("07_story_plots.py"))
story = importlib.util.module_from_spec(spec)
spec.loader.exec_module(story)
canvas, save, kde, INK, MUTED, FAINT = story.canvas, story.save, story.kde, story.INK, story.MUTED, story.FAINT
BLUE, ORANGE, AQUA, GRAY = story.BLUE, story.ORANGE, "#00b894", story.GRAY

config.use_market("DE_RECENT")
MD = data.load_market()
assert MD.days[-1] < pd.Timestamp("2026-01-01"), "2026 is the sealed test year"
RESULTS = config.FORECAST_DIR.parent
YEARS = (2024, 2025)
BEFORE = MD.positions("2019-01-01", "2023-12-31")          # days before the years used to compare models


def points(path):
    f = pd.read_parquet(path) if isinstance(path, Path) else path
    f = f.sort_values(["day", "hour"])
    return f.point.to_numpy().reshape(-1, 24)


def all_points():
    """Forecasts of every model for both years, and the real prices."""
    fc, second = forecasts.load_all(), RESULTS / "second_year"
    P = {}
    for y in YEARS:
        for name, file in (("lear", "lear_4windows"), ("dnn", "dnn"), ("tabpfn2", "tabpfn2")):
            P[name, y] = points(second / f"{file}_{y}.parquet")
    for name in ("naive", "chronos2_zs_covariates"):
        short = "naive" if name == "naive" else "chronos2"
        P[short, 2024] = points(second / f"{name}_2024.parquet")
        P[short, 2025] = points(fc[fc.model == name])
    for y in YEARS:
        P["mix", y] = (P["chronos2", y] + P["tabpfn2", y]) / 2
    T = {y: MD.price[MD.positions(f"{y}-01-01", f"{y}-12-31")] for y in YEARS}
    assert all(p.shape == T[k[1]].shape for k, p in P.items())
    return P, T


def copy_error():
    """How wrong is it to copy the price from k days ago?"""
    lags = np.arange(1, 15)
    e = np.array([np.abs(MD.price[BEFORE] - MD.price[BEFORE - k]).mean() for k in lags])
    assert e.argmin() == 0 and e[6] < e[2:6].min()             # the title below must stay true
    fig, ax = canvas("Yesterday is the best clue, then prices one week ago stand out",
                     "Average miss if you simply copy the price from some days ago (€/MWh), 2019 to 2023",
                     note="Lower is better.")
    used = np.isin(lags, baselines.PRICE_LAGS)
    ax.vlines(lags, 0, e, color=[BLUE if u else FAINT for u in used], lw=3)
    ax.scatter(lags, e, s=130, color=[BLUE if u else GRAY for u in used], zorder=3)
    for k, v, u in zip(lags, e, used):
        ax.text(k, v + e.max() * 0.045, f"{v:.0f}", ha="center", fontsize=12, fontweight="bold" if u else "normal", color=INK if u else MUTED)
    ax.set(ylim=(0, e.max() * 1.25), yticks=[], xlabel="Days ago")
    ax.set_xticks(lags)
    ax.scatter([0.02], [0.96], s=90, color=BLUE, transform=ax.transAxes)
    ax.text(0.04, 0.96, "Days we give to the models", transform=ax.transAxes, va="center", fontsize=12)
    save(fig, "15_copy_error")


def taming_spikes():
    """Prices before and after the median / asinh transformation, scaled on the same days."""
    x = MD.price[BEFORE].ravel()
    z = baselines.MedianAsinhScaler().fit(x[:, None]).transform(x[:, None])[:, 0]
    linear = (x - np.median(x)) / (1.4826 * np.median(np.abs(x - np.median(x))))
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.6))
    H = 6.6
    fig.subplots_adjust(left=0.09, right=0.95, top=1 - 1.45 / H, bottom=0.95 / H, hspace=0.62)
    fig.text(0.05, 1 - 0.42 / H, "Preprocessing: spikes are pulled closer, not deleted", fontsize=18, fontweight="bold", va="center")
    fig.text(0.05, 1 - 0.80 / H, f"The highest price, €{x.max():.0f}, moves from {linear.max():.0f} steps above the middle to only {z.max():.1f}.",
             fontsize=12, color=MUTED, va="center")
    fig.text(0.05, 0.22 / H, "Data: Bundesnetzagentur | SMARD.de (CC BY 4.0). German day-ahead electricity market.", fontsize=9, color=MUTED, va="center")
    fig.text(0.95, 0.22 / H, "Hourly prices, 2019 to 2023.", fontsize=9, color=MUTED, va="center", ha="right")
    lim = (min(linear.min(), z.min()) - 0.3, linear.max() + 0.6)
    grid = np.linspace(*lim, 900)
    for ax, v, c, t in ((axes[0], linear, ORANGE, "Before: a few extreme prices sit far away"), (axes[1], z, BLUE, "After: same order, but the extremes are closer")):
        d = kde(v, grid, 0.12)
        ax.fill_between(grid, d, color=c, alpha=0.22, lw=0)
        ax.plot(grid, d, color=c, lw=2)
        ax.plot([v.max()] * 2, [0, d.max() * 0.28], color=INK, lw=1.2)
        ax.text(v.max(), d.max() * 0.32, f"€{x.max():.0f}", ha="center", fontsize=11.5, fontweight="bold")
        ax.set_title(t, loc="left", fontsize=12.5, fontweight="bold", pad=8)
        ax.set(xlim=lim, ylim=(0, d.max() * 1.05), yticks=[])
    axes[1].set_xlabel("Distance from the middle price, in typical steps")
    save(fig, "16_taming_spikes")


BLOCKS = [("Price", 1), ("Price", 2), ("Price", 3), ("Price", 7), ("Demand forecast", 0), ("Demand forecast", 1), ("Demand forecast", 7),
          ("Wind + solar forecast", 0), ("Wind + solar forecast", 1), ("Wind + solar forecast", 7)]     # order of lear_features
KIND = {"Price": INK, "Demand forecast": ORANGE, "Wind + solar forecast": BLUE}
WHEN = {0: "the day itself", 1: "1 day before", 2: "2 days before", 3: "3 days before", 7: "7 days before"}


def input_map():
    """The 240 inputs as 10 rows of 24 hours, coloured by a real example day."""
    pos = MD.positions("2025-06-02", "2025-06-02")
    x = baselines.lear_features(MD, pos)[0][0].reshape(10, 24)
    fig, ax = canvas("What a model sees before predicting one day: 240 numbers",
                     "Example: Monday 2 June 2025. Each row is one day of 24 hours. Taller means higher.", height=7.4,
                     note="Each kind of data has its own scale.")
    fig.subplots_adjust(left=0.35)
    order = [3, 2, 1, 0, 6, 5, 4, 9, 8, 7]
    y = 0.0
    for n, i in enumerate(order):
        kind, lag = BLOCKS[i]
        if n in (4, 7):
            y -= 0.55
        same = [j for j, b in enumerate(BLOCKS) if b[0] == kind]
        lo, hi = min(0, x[same].min()), x[same].max()
        ax.bar(np.arange(24), (x[i] - lo) / (hi - lo) * 0.82, bottom=y, width=0.82, color=KIND[kind], alpha=1 if lag == 0 else 0.72, lw=0)
        ax.text(-1.1, y + 0.3, WHEN[lag], ha="right", fontsize=12, fontweight="bold" if lag == 0 else "normal", color=INK if lag == 0 else MUTED)
        if n in (0, 4, 7):
            ax.text(-12.6, y + 0.3, kind.replace(" forecast", "\nforecast"), fontsize=12.5, fontweight="bold", color=INK, va="center")
        y -= 1
    ax.set(xlim=(-0.6, 23.6), ylim=(y + 0.8, 1.0), yticks=[])
    ax.set_xticks([0, 6, 12, 18, 23], ["00:00", "06:00", "12:00", "18:00", "23:00"])
    save(fig, "17_input_map")


def lear_inputs():
    """Which blocks of inputs LEAR relies on. Trained on the four years before 2024."""
    t = MD.pos("2024-01-01")
    pos = np.arange(t - 1456, t)
    assert MD.days[pos[-1]] == pd.Timestamp("2023-12-31")
    x, dummies = baselines.lear_features(MD, pos)
    x = baselines.MedianAsinhScaler().fit(x).transform(x)
    y = baselines.MedianAsinhScaler().fit(MD.price[pos]).transform(MD.price[pos])
    full, spread = np.hstack([x, dummies]), x.std(0)
    share, kept = np.zeros(10), []
    for h in range(24):
        alpha = max(LassoLarsIC(criterion="aic", max_iter=2500).fit(full, y[:, h]).alpha_, 1e-6)
        c = Lasso(alpha=alpha, max_iter=2500).fit(full, y[:, h]).coef_[:240]
        w = np.abs(c) * spread
        share += w.reshape(10, 24).sum(1) / w.sum() / 24 * 100
        kept.append(np.count_nonzero(c))
    assert share.argmax() == 0                                 # the title below must stay true
    fig, ax = canvas("LEAR leans most on yesterday's prices",
                     f"Share of LEAR's total weight. It keeps about {np.mean(kept):.0f} of the 240 inputs for each hour and drops the rest.", height=6.4,
                     note="Trained on 2020 to 2023.")
    fig.subplots_adjust(left=0.39)
    order = np.argsort(share)
    for i, k in enumerate(order):
        kind, lag = BLOCKS[k]
        ax.barh(i, share[k], height=0.62, color=KIND[kind], lw=0)
        ax.text(share[k] + 0.5, i, f"{share[k]:.0f}%", va="center", fontsize=12, fontweight="bold")
        ax.text(-0.6, i, f"{kind}, {WHEN[lag]}", va="center", ha="right", fontsize=12)
    ax.set(xlim=(0, share.max() * 1.15), yticks=[], xticks=[])
    ax.spines["bottom"].set_visible(False)
    save(fig, "18_lear_inputs")
    return dict(zip([f"{a} {b}" for a, b in BLOCKS], share.round(1))), np.mean(kept)


def fair_split():
    """Which year is used for what, and how the walk-forward test moves."""
    fig, ax = canvas("How we avoid fooling ourselves", "Each year has one job, and a model never sees prices from the days it must predict", height=6.2)
    fig.subplots_adjust(left=0.05)
    jobs = [(2018.75, 2023, "#e4e4e4", "History", "models learn"), (2023, 2024, "#cce3fd", "2023", "choose the\nDNN"),
            (2024, 2026, BLUE, "2024 and 2025", "compare models,\ntest ideas"), (2026, 2027, INK, "2026", "sealed:\nscored once")]
    for a, b, c, t, s in jobs:
        ax.add_patch(plt.Rectangle((a + 0.02, 6.0), b - a - 0.04, 1.0, color=c, lw=0))
        ax.text((a + b) / 2, 6.5, t, ha="center", va="center", fontsize=12.5, fontweight="bold", color="white" if c in (BLUE, INK) else INK)
        ax.text((a + b) / 2, 5.82, s, ha="center", va="top", fontsize=11, color=MUTED)
    ax.text(2018.77, 4.35, "Inside each test year, the window moves forward. Example with four years of history:", fontsize=12.5, fontweight="bold")
    for i, (start, label) in enumerate(((2024.0, "First week to predict"), (2024.55, "A later week"), (2025.1, "Even later"))):
        y = 3.3 - 0.95 * i
        ax.add_patch(plt.Rectangle((start - 3.99, y), 3.99, 0.5, color="#cce3fd", lw=0))
        ax.add_patch(plt.Rectangle((start + 0.02, y), 0.13, 0.5, color=ORANGE, lw=0))
        ax.text(start - 2, y + 0.25, "past prices the model may use", ha="center", va="center", fontsize=11)
        ax.text(start + 0.22, y + 0.25, label, va="center", fontsize=11)
    ax.set(xlim=(2018.75, 2027), ylim=(1.0, 7.2), xticks=[], yticks=[])
    ax.spines["bottom"].set_visible(False)
    save(fig, "19_fair_split")


def ranking(P, T):
    """Average error of every model in both years."""
    names = {"naive": "Copy past prices", "dnn": "DNN (neural network)", "lear": "LEAR (classic model)", "chronos2": "Chronos-2",
             "tabpfn2": "TabPFN-2", "mix": "Both AIs together"}
    e = pd.DataFrame({y: {m: np.abs(P[m, y] - T[y]).mean() for m in names} for y in YEARS})
    gain = (1 - e.loc["mix"] / e.loc["lear"]) * 100
    fig, ax = canvas(f"Both AIs together miss {gain.min():.0f}–{gain.max():.0f}% less than the classic model",
                     "Average error (€/MWh). Lower is better.", height=5.8)
    fig.subplots_adjust(left=0.29)
    for i, m in enumerate(reversed(list(names))):
        c = {"mix": INK, "chronos2": BLUE, "tabpfn2": AQUA, "lear": ORANGE}.get(m, GRAY)
        a, b = e.loc[m, 2024], e.loc[m, 2025]
        ax.plot([0, max(a, b)], [i, i], color=FAINT, lw=2, zorder=1)
        ax.scatter([a], [i], s=130, facecolor="white", edgecolor=c, lw=2.4, zorder=3)
        ax.scatter([b], [i], s=130, color=c, zorder=2, edgecolor="white", lw=1)
        ax.text(max(a, b) + 0.9, i, f"{a:.2f}  /  {b:.2f}", va="center", fontsize=12, fontweight="bold" if m == "mix" else "normal")
        ax.text(-0.6, i, names[m], ha="right", va="center", fontsize=12.5, fontweight="bold" if m == "mix" else "normal")
    ax.scatter([20.6], [1.0], s=110, facecolor="white", edgecolor=MUTED, lw=2.2)
    ax.text(21.3, 1.0, "2024 (first number)", va="center", fontsize=11.5, color=MUTED)
    ax.scatter([20.6], [0.45], s=110, color=MUTED)
    ax.text(21.3, 0.45, "2025 (second number)", va="center", fontsize=11.5, color=MUTED)
    ax.set(xlim=(0, 34), ylim=(-0.5, 5.5), xticks=[], yticks=[])
    ax.spines["bottom"].set_visible(False)
    save(fig, "20_ranking")
    return e.round(2)


def finetune_curves():
    """Validation loss while fine-tuning."""
    log = json.loads((RESULTS / "tables" / "finetune_log.json").read_text())
    fig, ax = canvas("Fine-tuning: too little data, and the model gets worse again",
                     "Error on 2024 while training Chronos-2 on German prices (validation loss). Lower is better.",
                     note="The vertical axis does not start at zero.")
    fig.subplots_adjust(right=0.80)
    for m, c in ((3, ORANGE), (12, "#84b9f3"), (48, BLUE)):
        v = np.array(log[f"chronos2_ft_{m}m"]["val_history"])
        i = v[:, 1].argmin()
        ax.plot(v[:, 0], v[:, 1], color=c, lw=2.6)
        ax.plot(v[i, 0], v[i, 1], "o", color=c, ms=10, mec="white", mew=2, zorder=4)
        ax.text(v[-1, 0] + 40, v[-1, 1], f"{m} months\n(best: step {v[i, 0]:.0f})", va="center", fontsize=11.5)
    ax.set(xlim=(0, 2000), xlabel="Training steps")
    ax.set_xticks([0, 500, 1000, 1500, 2000])
    save(fig, "21_finetune_curves")


def idea_scores(P, T):
    """Change in error from each idea, against Chronos-2 as it is."""
    fc, checks = forecasts.load_all(), RESULTS / "checks"
    base = {y: np.abs(P["chronos2", y] - T[y]).mean() for y in YEARS}
    change = lambda p, y: 100 * (np.abs(p - T[y]).mean() / base[y] - 1)
    rows = [("Average with TabPFN-2", {y: change(P["mix", y], y) for y in YEARS}),
            ("Average with LEAR", {y: change((P["chronos2", y] + P["lear", y]) / 2, y) for y in YEARS}),
            ("Average with the DNN", {y: change((P["chronos2", y] + P["dnn", y]) / 2, y) for y in YEARS})]
    rows += [(f"Fine-tune on {m} months", {2025: change(points(fc[fc.model == f"chronos2_ft_{m}m"]), 2025)}) for m in (12, 48, 3)]
    rows += [(f"History of {d} days, not 85", {y: change(points(checks / f"chronos2_history_{d}d_{y}.parquet"), y) for y in YEARS}) for d in (170, 340, 28)]
    rows += [("Add gas, coal, CO2 prices", {y: change(points(checks / f"chronos_with_fuel_prices_{y}.parquet"), y) for y in YEARS})]
    fig, ax = canvas("We tried ten ideas. One clearly helped.", "Change in average error compared with Chronos-2 as it is. Left is better.", height=6.8,
                     note="Fine-tuning was tested on 2025 only.")
    fig.subplots_adjust(left=0.33)
    ax.axvspan(-14, 0, color=AQUA, alpha=0.08, lw=0)
    ax.axvline(0, color=MUTED, lw=1.2)
    for i, (name, v) in enumerate(reversed(rows)):
        c = AQUA if max(v.values()) < -2 else ORANGE if min(v.values()) > 2 else GRAY
        if len(v) == 2:
            ax.plot(list(v.values()), [i, i], color=c, lw=3, alpha=0.5, zorder=2)
        for y, k in v.items():
            ax.scatter([k], [i], s=125, facecolor="white" if y == 2024 else c, edgecolor=c, lw=2.4, zorder=3 if y == 2025 else 4)
        ax.text(-14.6, i, name, ha="right", va="center", fontsize=12, fontweight="bold" if c == AQUA else "normal")
    ax.text(-13.6, 9.75, "Better", fontsize=12, fontweight="bold")
    ax.text(7.8, 9.75, "Worse", fontsize=12, fontweight="bold", ha="right")
    ax.scatter([-13.2], [0.75], s=100, facecolor="white", edgecolor=MUTED, lw=2.2)
    ax.text(-12.6, 0.75, "2024", va="center", fontsize=11.5, color=MUTED)
    ax.scatter([-13.2], [0.1], s=100, color=MUTED)
    ax.text(-12.6, 0.1, "2025", va="center", fontsize=11.5, color=MUTED)
    ax.set(xlim=(-14, 8), ylim=(-0.6, 10.2), yticks=[])
    ax.set_xticks([-10, -5, 0, 5], ["−10%", "−5%", "0", "+5%"])
    save(fig, "22_ideas")
    return {n: {y: round(k, 1) for y, k in v.items()} for n, v in rows}


def information_first(T):
    """Chronos-2 with and without the demand, wind and solar forecasts, by type of hour (hypothesis H1)."""
    fc = forecasts.load_all()
    without, with_ = (points(fc[fc.model == m]) for m in ("chronos2_zs_univariate", "chronos2_zs_covariates"))
    lear, real = points(RESULTS / "second_year/lear_4windows_2025.parquet"), T[2025]
    res = MD.covariates["res_fc"]
    limit = np.quantile(res[MD.positions("2024-01-01", "2024-12-31")], 0.8)          # rule set in advance: top 20% of 2024
    windy = res[MD.positions("2025-01-01", "2025-12-31")] > limit
    rows = [("All hours", np.ones_like(windy)), ("Very windy or sunny hours", windy), ("Other hours", ~windy), ("Prices below zero", real < 0)]
    e = {n: [np.abs(p - real)[k].mean() for p in (without, with_, lear)] for n, k in rows}
    cut = 100 * (1 - e["All hours"][1] / e["All hours"][0])
    fig, ax = canvas(f"Weather and demand forecasts cut the error by {cut:.0f}%",
                     "Average error of Chronos-2 in 2025 (€/MWh), without any training. Left is better.", height=5.6)
    fig.subplots_adjust(left=0.29, top=1 - 1.65 / 5.6)
    for i, (n, v) in enumerate(reversed(list(e.items()))):
        ax.plot(v[:2], [i, i], color=BLUE, lw=3, alpha=0.35, zorder=1)
        ax.scatter(v[0], i, s=150, color=GRAY, zorder=3)
        ax.scatter(v[1], i, s=150, color=BLUE, zorder=3)
        ax.plot([v[2]] * 2, [i - 0.24, i + 0.24], color=ORANGE, lw=3, zorder=2)
        ax.text(v[0] + 0.5, i, f"{v[0]:.1f}", va="center", fontsize=12)
        ax.text(v[1] - 0.5, i, f"{v[1]:.1f}", va="center", ha="right", fontsize=12, fontweight="bold")
        ax.text(5.6, i, n, va="center", ha="right", fontsize=12.5, fontweight="bold" if n == "All hours" else "normal")
    y = 1 - 1.25 / 5.6
    for x, c, t in ((0.055, GRAY, "Past prices only"), (0.27, BLUE, "+ demand, wind and solar forecasts"), (0.64, ORANGE, "LEAR (gets the same forecasts)")):
        fig.add_artist(plt.Line2D([x], [y], color=c, marker="|" if c == ORANGE else "o", ms=13 if c == ORANGE else 9, mew=3 if c == ORANGE else 1, ls=""))
        fig.text(x + 0.018, y, t, va="center", fontsize=11.5)
    ax.set(xlim=(6, 26), ylim=(-0.5, 3.5), xticks=[], yticks=[])
    ax.spines["bottom"].set_visible(False)
    save(fig, "23_information_first")
    return {n: np.round(v, 2).tolist() for n, v in e.items()}


def error_shapes(P, T):
    """Distribution of forecast minus real price for every model, 2024 and 2025 together, all on the same scale."""
    rows = [("naive", "Copy past prices", GRAY), ("dnn", "DNN", "#8a6d3b"), ("lear", "LEAR", ORANGE),
            ("chronos2", "Chronos-2", BLUE), ("tabpfn2", "TabPFN-2", AQUA), ("mix", "Both AIs together", "#7b4fd0")]
    err = {m: np.concatenate([(P[m, y] - T[y]).ravel() for y in YEARS]) for m, _, _ in rows}
    real = np.concatenate([T[y].ravel() for y in YEARS])
    grid = np.linspace(-60, 60, 600)
    dens = {m: kde(e, grid, 2.0) for m, e in err.items()}
    unit = max(d.max() for d in dens.values()) / 1.45
    near = {m: 100 * (np.abs(e) <= 10).mean() for m, e in err.items()}
    height = 8.0
    fig, ax = canvas(f"Both AIs together land within €10 of the real price {near['mix']:.0f}% of the time",
                     "Forecast minus real price, every hour of 2024 and 2025. Taller and narrower is better.", height=height,
                     note="Errors beyond ±€60 are not shown.")
    fig.subplots_adjust(left=0.23, right=0.80, top=1 - 1.75 / height)
    ax.plot([0, 0], [0, len(rows) - 0.1], color=MUTED, lw=1, ls=(0, (6, 4)), zorder=60)
    for i, (m, name, c) in enumerate(rows):
        base, d = len(rows) - 1 - i, dens[m] / unit
        ax.fill_between(grid, base, base + d, color="white", lw=0, zorder=2 * i)
        ax.fill_between(grid, base, base + d, color=c, alpha=0.28, lw=0, zorder=2 * i)
        ax.plot(grid, base + d, color=c, lw=2, zorder=2 * i + 1)
        bold = "bold" if m == "mix" else "normal"
        ax.text(-63, base + 0.1, name, ha="right", fontsize=12.5, fontweight=bold)
        ax.text(70, base + 0.1, f"{near[m]:.0f}%", ha="center", fontsize=12.5, fontweight=bold)
        ax.text(84, base + 0.1, f"{err[m].mean():+.1f}".replace("-", "−").replace("+0.0", "0.0"), ha="center", fontsize=12.5, fontweight=bold)
    top = len(rows) - 0.02
    ax.text(70, top, "Within\n€10", ha="center", fontsize=11, color=MUTED)
    ax.text(84, top, "Average\nlean (€)", ha="center", fontsize=11, color=MUTED)
    ax.text(-3, top, "too low", ha="right", fontsize=11.5, color=MUTED)
    ax.text(3, top, "too high", ha="left", fontsize=11.5, color=MUTED)
    ax.set(xlim=(-60, 60), ylim=(0, len(rows) - 0.1), yticks=[], xlabel="Forecast minus real price (€/MWh)")
    ax.set_xticks([-60, -40, -20, 0, 20, 40, 60], ["−60", "−40", "−20", "0", "+20", "+40", "+60"])
    save(fig, "24_error_shapes")
    lo, hi = np.quantile(real, [0.05, 0.95])
    return pd.DataFrame({m: {"mean": e.mean(), "median": np.median(e), "within 10": near[m], "too high %": 100 * (e > 0).mean(),
                             "50+ too high %": 100 * (e > 50).mean(), "50+ too low %": 100 * (e < -50).mean(),
                             "beyond 60 %": 100 * (np.abs(e) > 60).mean(), "lean, top 5% prices": e[real >= hi].mean(),
                             "lean, below zero": e[real < 0].mean(), "lean 2024": (P[m, 2024] - T[2024]).mean(),
                             "lean 2025": (P[m, 2025] - T[2025]).mean()} for m, e in err.items()}).T.round(2)


def typical_week(P, T, year=2025):
    """Every model against the real price, in the full week whose error is closest to the median week."""
    rows = [("naive", "Copy past prices", GRAY), ("dnn", "DNN (neural network)", "#8a6d3b"), ("lear", "LEAR (classic model)", ORANGE),
            ("chronos2", "Chronos-2", BLUE), ("tabpfn2", "TabPFN-2", AQUA), ("mix", "Both AIs together (our final choice)", "#7b4fd0")]
    days, real = MD.days[MD.positions(f"{year}-01-01", f"{year}-12-31")], T[year]
    # the week is chosen by the average error of all models shown, so it favours none of them
    daily = np.mean([np.abs(P[m, year] - real).mean(1) for m, _, _ in rows], axis=0)
    starts = [i for i in range(len(days) - 6) if days[i].dayofweek == 0]
    weekly = np.array([daily[i:i + 7].mean() for i in starts])
    i = starts[np.abs(weekly - np.median(weekly)).argmin()]
    height, x, truth = 12.2, np.arange(168), real[i:i + 7].ravel()
    fig, first = canvas("Each model against the real price",
                        f"A typical week: {days[i]:%-d %B} to {days[i + 6]:%-d %B %Y}. The shaded gap is the error.", height=height)
    first.remove()
    axes = fig.subplots(len(rows), 1, sharex=True, sharey=True,
                        gridspec_kw=dict(left=0.09, right=0.95, top=1 - 1.75 / height, bottom=0.85 / height, hspace=0.42))
    week_error = {}
    for ax, (m, name, c) in zip(axes, rows):
        pred = P[m, year][i:i + 7].ravel()
        week_error[m] = round(np.abs(pred - truth).mean(), 1)
        ax.fill_between(x, truth, pred, color=c, alpha=0.22, lw=0)
        ax.plot(x, truth, color=INK, lw=1.6)
        ax.plot(x, pred, color=c, lw=2)
        ax.text(0, 1.07, name, transform=ax.transAxes, fontsize=12.5, fontweight="bold")
        ax.text(1, 1.07, f"average error: this week €{week_error[m]:.1f}, all of {year} €{np.abs(P[m, year] - real).mean():.1f}",
                transform=ax.transAxes, ha="right", fontsize=11.5, color=MUTED)
        ax.set(xlim=(0, 167))
        ax.yaxis.set_major_locator(plt.MaxNLocator(3, integer=True))
        ax.spines["bottom"].set_visible(ax is axes[-1])
    axes[-1].set_xticks(np.arange(12, 168, 24), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    fig.supylabel("Price (€/MWh)", x=0.018, fontsize=12, color=MUTED)
    y = 1 - 1.18 / height
    fig.add_artist(plt.Line2D([0.05, 0.075], [y, y], color=INK, lw=2.5))
    fig.text(0.083, y, "Real price", va="center", fontsize=11.5)
    for k, (_, _, c) in enumerate(rows):
        fig.add_artist(plt.Line2D([0.20 + 0.014 * k, 0.211 + 0.014 * k], [y, y], color=c, lw=2.5))
    fig.text(0.292, y, "Forecast (coloured line)", va="center", fontsize=11.5)
    save(fig, "7_typical_week")
    return f"{days[i].date()}", week_error


if __name__ == "__main__":
    copy_error()
    taming_spikes()
    input_map()
    print(lear_inputs())
    fair_split()
    P, T = all_points()
    print(ranking(P, T))
    finetune_curves()
    print(idea_scores(P, T))
    print(typical_week(P, T))
    print(information_first(T))
    print(error_shapes(P, T).to_string())
