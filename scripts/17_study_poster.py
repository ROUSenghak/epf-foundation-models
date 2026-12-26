"""Landscape poster of the whole study (A2, prints at any A size). Uses 2024 and 2025 only (2026 is the sealed test).

    PYTHONPATH=src python scripts/17_study_poster.py   # writes results/DE_RECENT/figures/story/26_study_poster.png and .pdf

Every result is computed from the forecasts, and the asserts stop the script if a sentence is no longer true.
"""
import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from epf import forecasts

spec = importlib.util.spec_from_file_location("stage", Path(__file__).with_name("15_stage_plots.py"))
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)
INK, MUTED, FAINT, GRAY, BLUE, ORANGE, AQUA = (getattr(stage, n) for n in "INK MUTED FAINT GRAY BLUE ORANGE AQUA".split())
BROWN, PURPLE = "#8a6d3b", "#7b4fd0"
plt.rcParams["pdf.fonttype"] = 42

W, H = 23.39, 16.54                                         # inches, A2 landscape
C1, W1, C2, W2, C3, W3 = 0.95, 5.95, 7.75, 7.75, 16.35, 6.09  # left edge and width of the three columns
fig = plt.figure(figsize=(W, H), facecolor="white")
R = fig.canvas.get_renderer()


def put(x, y, s, size=18, **k):
    """One line of text; x and y (of the baseline) in inches from the top left."""
    return fig.text(x / W, 1 - y / H, s, fontsize=size, va="baseline", **k)


def width(s, size, weight="normal"):
    t = put(0, 0, s, size, fontweight=weight)
    w = t.get_window_extent(R).width / fig.dpi
    t.remove()
    return w


def para(x, y, s, w, size=18, gap=1.38, **k):
    """Wrapped paragraph; returns the baseline of the next line."""
    line = ""
    for word in s.split():
        if line and width(f"{line} {word}", size, k.get("fontweight", "normal")) > w:
            put(x, y, line, size, **k)
            y, line = y + size * gap / 72, word
        else:
            line = f"{line} {word}".strip()
    put(x, y, line, size, **k)
    return y + size * gap / 72


def head(x, y, w, n, s):
    fig.add_artist(plt.Line2D([x / W, (x + w) / W], [1 - (y - 0.48) / H] * 2, color=INK, lw=1.6))
    put(x, y, n, 25, fontweight="bold", color=MUTED)
    put(x + 0.42, y, s, 25, fontweight="bold")


def axes(x, y, w, h):
    ax = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    ax.set(xticks=[], yticks=[])
    ax.spines[:].set_visible(False)
    return ax


def dot(x, y, c):
    fig.add_artist(plt.Rectangle((x / W, 1 - y / H), 0.17 / W, 0.17 / H, transform=fig.transFigure, color=c, lw=0))


def beats(a, b, P, T, y, rng):
    """The project's rule: lower error, one-sided Diebold-Mariano p < 0.05, and the weekly-resampled 95% interval above zero."""
    g = (np.abs(P[b, y] - T[y]) - np.abs(P[a, y] - T[y])).mean(1)
    n = len(g)
    boot = [np.concatenate([g[i:i + 7] for i in rng.integers(0, n - 6, n // 7 + 1)])[:n].mean() for _ in range(4000)]
    p = 1 - stats.norm.cdf(g.mean() / (g.std(ddof=1) / np.sqrt(n)))
    return g.mean() > 0 and p < 0.05 and np.percentile(boot, 2.5) > 0


def main():
    P, T = stage.all_points()
    err = {k: np.abs(p - T[k[1]]).mean() for k, p in P.items()}
    fc = forecasts.load_all()
    m = {n: np.abs(stage.points(fc[fc.model == f"chronos2_{n}"]) - T[2025]).mean()
         for n in ("zs_univariate", "zs_covariates", "ft_3m", "ft_12m", "ft_48m")}
    cut = 100 * (1 - m["zs_covariates"] / m["zs_univariate"])
    gain = [100 * (1 - err["mix", y] / err["lear", y]) for y in stage.YEARS]
    rng = np.random.default_rng(42)
    assert all(beats(a, "lear", P, T, y, rng) for a in ("chronos2", "tabpfn2", "mix") for y in stage.YEARS)
    assert beats("mix", "tabpfn2", P, T, 2024, rng) and not beats("mix", "tabpfn2", P, T, 2025, rng)
    assert min(m["ft_3m"], m["ft_12m"], m["ft_48m"]) > m["zs_covariates"] - 0.1

    # ---- header
    put(C1, 1.45, "Can ready-made AI models predict electricity prices?", 53, fontweight="bold")
    put(C1, 2.12, f"In 2024 and 2025, yes. Two pretrained models together had {gain[0]:.0f}% and {gain[1]:.0f}% lower errors than LEAR, a standard model in the field.", 23.5, color=MUTED)

    # ---- 1 question
    top = 3.35
    head(C1, top, W1, "1", "The question")
    y = para(C1, top + 0.50, "Every day around noon, an auction sets Germany’s electricity prices for the next day. Standard models learn from past "
             "German prices and are re-trained all the time. Can pretrained AI models do better without that training?", W1)

    # ---- 2 data
    y += 0.62
    head(C1, y, W1, "2", "The data")
    y = para(C1, y + 0.50, "Hourly German data from SMARD, since October 2018: prices, demand forecasts, and wind and solar forecasts.", W1) + 0.12
    for years, role, c in (("2018–2022", "History to learn from", FAINT), ("2023", "Choosing the DNN settings", FAINT),
                           ("2024–2025", "Comparing the models", GRAY), ("2026", "Final test, not scored yet", INK)):
        dot(C1, y, c)
        put(C1 + 0.32, y, years, 18, fontweight="bold")
        put(C1 + 1.85, y, role, 18)
        y += 0.37

    # ---- 3 models
    y += 0.50
    head(C1, y, W1, "3", "The models")
    y += 0.50
    for group, rows in (("Trained on German prices, every week", (("LEAR", "24 regressions, one per hour", ORANGE), ("DNN", "neural network", BROWN))),
                        ("Pretrained, no training by me", (("Chronos-2", "made for time series", BLUE), ("TabPFN-2", "made for tables", AQUA),
                                                          ("Both together", "simple 50/50 average", PURPLE))),
                        ("Simple reference", (("Copy past prices", "yesterday or last week", GRAY),))):
        put(C1, y, group, 16, color=MUTED)
        y += 0.36
        for name, what, c in rows:
            dot(C1, y, c)
            put(C1 + 0.32, y, name, 18, fontweight="bold")
            put(C1 + 2.42, y, what, 18)
            y += 0.36
        y += 0.10
    print("column 1 ends at", round(y, 2))

    # ---- 4 results
    head(C2, top, W2, "4", "Both AI models beat LEAR in both years")
    put(C2, top + 0.45, "Average error in €/MWh. Bars: mean of both years. Lower is better.", 16, color=MUTED)
    rows = [("Copy past prices", "naive", GRAY), ("DNN", "dnn", BROWN), ("LEAR", "lear", ORANGE), ("Chronos-2", "chronos2", BLUE),
            ("TabPFN-2", "tabpfn2", AQUA), ("Both together", "mix", PURPLE)]
    ax = axes(C2 + 2.05, top + 0.98, W2 - 2.05, 3.45)
    ax.set(xlim=(0, 41), ylim=(-0.5, 5.5))
    for x, s in ((33.5, "2024"), (39.5, "2025")):
        put(C2 + 2.05 + (W2 - 2.05) * x / 41, top + 0.93, s, 16, color=MUTED, ha="right")
    for i, (name, k, c) in enumerate(rows):
        w = "bold" if k == "mix" else "normal"
        a, b = err[k, 2024], err[k, 2025]
        ax.barh(5 - i, (a + b) / 2, height=0.58, color=c)
        ax.text(-0.6, 5 - i, name, ha="right", va="center", fontsize=18, fontweight=w)
        ax.text(33.5, 5 - i, f"{a:.1f}", ha="right", va="center", fontsize=19, fontweight=w)
        ax.text(39.5, 5 - i, f"{b:.1f}", ha="right", va="center", fontsize=19, fontweight=w)
    y = para(C2, top + 4.85, "“Beat” means a lower error that also passes two statistical checks. The average beats TabPFN-2 alone "
             "clearly in 2024, but not in 2025.", W2, 16, color=MUTED)

    # ---- example week, chosen as in 15_stage_plots.typical_week
    days = stage.MD.days[stage.MD.positions("2025-01-01", "2025-12-31")]
    daily = np.mean([np.abs(P[k, 2025] - T[2025]).mean(1) for _, k, _ in rows], axis=0)
    starts = [i for i in range(len(days) - 6) if days[i].day_of_week == 0]
    weekly = np.array([daily[i:i + 7].mean() for i in starts])
    i = starts[np.abs(weekly - np.median(weekly)).argmin()]
    real, pred, x = T[2025][i:i + 7].ravel(), P["mix", 2025][i:i + 7].ravel(), np.arange(168)
    y += 0.68
    head(C2, y, W2, "5", "What a typical week looks like")
    put(C2, y + 0.45, f"{days[i]:%-d} to {days[i + 6]:%-d %B %Y}, price in €/MWh. The shaded gap is the error.", 16, color=MUTED)
    ly = y + 0.86
    for lx, c, s in ((0, INK, "Real price"), (1.75, PURPLE, "Forecast of both AI models together")):
        fig.add_artist(plt.Line2D([(C2 + lx) / W, (C2 + lx + 0.35) / W], [1 - (ly - 0.07) / H] * 2, color=c, lw=3))
        put(C2 + lx + 0.45, ly, s, 16)
    ax = axes(C2 + 0.55, ly + 0.2, W2 - 0.55, 13.35 - ly - 0.2)
    ax.fill_between(x, real, pred, color=PURPLE, alpha=0.22, lw=0)
    ax.plot(x, real, color=INK, lw=2)
    ax.plot(x, pred, color=PURPLE, lw=2.6)
    ax.axhline(0, color=FAINT, lw=1.2, zorder=0)
    ax.set_xlim(0, 167)
    ax.set_yticks([0, 100, 200])
    ax.set_xticks(np.arange(12, 168, 24), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.tick_params(labelsize=16)

    # ---- 6 inputs against training
    head(C3, top, W3, "6", "Inputs helped, training didn’t")
    put(C3, top + 0.45, "Average error of Chronos-2 in 2025 (€/MWh)", 16, color=MUTED)
    ax = axes(C3 + 2.55, top + 0.70, W3 - 2.55, 2.75)
    ax.set(xlim=(0, 21.5), ylim=(-0.5, 4.5))
    for i, (name, k) in enumerate((("Past prices only", "zs_univariate"), ("+ the forecasts", "zs_covariates"), ("+ trained on 3 months", "ft_3m"),
                                   ("+ trained on 1 year", "ft_12m"), ("+ trained on 4 years", "ft_48m"))):
        best = k == "zs_covariates"
        w = "bold" if best else "normal"
        ax.barh(4 - i, m[k], height=0.58, color=BLUE if best else GRAY)
        ax.text(-0.5, 4 - i, name, ha="right", va="center", fontsize=17, fontweight=w)
        ax.text(m[k] + 0.4, 4 - i, f"{m[k]:.1f}", va="center", fontsize=18, fontweight=w)
    y = para(C3, top + 3.88, f"Demand, wind and solar forecasts cut the error by {cut:.0f}%. Extra training on German prices (fine-tuning) gave "
             "no clear gain, and with only 3 months of data it made things worse.", W3)
    y = para(C3, y + 0.12, "Also left out: gas, coal and CO₂ prices, which made Chronos-2 worse.", W3)

    # ---- 7 limits
    y += 0.62
    head(C3, y, W3, "7", "What to keep in mind")
    y += 0.50
    for s in ("The wind and solar forecasts come out after the auction, so real-world errors would probably be a little higher.",
              "2024 and 2025 also guided my choices, so these scores may be a bit optimistic.",
              "Chronos-2 may have seen 2024 prices when it was first built.",
              "One country, and only one fine-tuning setup."):
        put(C3, y, "•", 18)
        y = para(C3 + 0.28, y, s, W3 - 0.28) + 0.09
    print("column 3 ends at", round(y, 2))

    # ---- next step and footer
    fig.add_artist(plt.Rectangle((0, 1 - 15.35 / H), 1, 1.15 / H, transform=fig.transFigure, color=INK, lw=0))
    put(C1, 14.90, "Next: one final test on 2026", 29, fontweight="bold", color="white")
    put(W - C1, 14.89, "The models are frozen and the rules are published. The result will be shared, whatever it is.", 20, color="white", ha="right")
    put(C1, 15.95, "github.com/ROUSenghak/epf-foundation-models", 20, fontweight="bold")
    put(W - C1, 15.94, "Data: Bundesnetzagentur | SMARD.de (CC BY 4.0). Built with PriorLabs-TabPFN.", 14, color=MUTED, ha="right")

    out = stage.RESULTS / "figures" / "story" / "26_study_poster"
    fig.savefig(f"{out}.png", dpi=170)
    fig.savefig(f"{out}.pdf")


if __name__ == "__main__":
    main()
