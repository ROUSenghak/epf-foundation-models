"""The main results in the figure style of the Chronos-2 paper (Ansari et al., 2026, arXiv:2610.41956).

    PYTHONPATH=src python scripts/20_paper_style.py        # writes results/DE_RECENT/figures/story/29_paper_style.png and .pdf

The style: rounded panels with a bold letter, grey bars with one purple highlight, 95% error bars, thin grid,
one colour and one marker per model, and forecasts over the real values in dark blue. Uses 2024 and 2025 only.
"""
import importlib.util
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyBboxPatch

from epf import config, figstyle, forecasts

spec = importlib.util.spec_from_file_location("stage", Path(__file__).with_name("15_stage_plots.py"))
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)
MD, YEARS, points = stage.MD, stage.YEARS, stage.points

# Colours read from the paper's figures
PURPLE, LILAC, GREY, EDGE = "#916cb4", "#b49bcc", "#bdbdbd", "#4d4d4d"
ORANGE, GREEN, SKY = "#d55e00", "#009e73", "#47a2de"
REAL = "#2c3e50"
KEYS = {"naive": "naive", "dnn": "dnn", "lear": "lear", "chronos2": "chronos", "tabpfn2": "tabpfn", "mix": "mix"}
COLORS, MARKERS = ({k: d[v] for k, v in KEYS.items()} for d in (figstyle.COLOR, figstyle.MARKER))          # the same in every figure of the project
NAMES = {"naive": "Naive", "dnn": "DNN", "lear": "LEAR", "chronos2": "Chronos-2", "tabpfn2": "TabPFN-2", "mix": "Both AIs"}

plt.rcdefaults()
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 9,
    "axes.titlesize": 10.5, "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.9, "axes.axisbelow": True,
    "grid.color": "#e3e3e3", "grid.linewidth": 0.7, "xtick.major.size": 3, "ytick.major.size": 3,
    "legend.framealpha": 0.9, "legend.edgecolor": "#cccccc", "pdf.fonttype": 42,
})
W, H = 11.0, 12.1                                        # figure size in inches; all positions below are in inches


def panel(fig, x, y, w, h, letter):
    """A rounded box with a bold letter in the corner."""
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.18", fc="none", ec="#555555", lw=1.1,
                                  transform=fig.dpi_scale_trans))
    fig.text((x + 0.1) / W, (y + h - 0.1) / H, letter, fontsize=13, fontweight="bold", va="top")


def axes(fig, x, y, w, h, **kw):
    return fig.add_axes((x / W, y / H, w / W, h / H), **kw)


def tint(color, strength):
    """The colour mixed with white."""
    return tuple(1 - strength * (1 - c) for c in to_rgb(color))


def week_draws(n, B=4000):
    """Day numbers for B resamples of whole weeks."""
    start = np.random.default_rng(config.SEED).integers(0, n - 6, (B, n // 7 + 1))
    return (start[..., None] + np.arange(7)).reshape(B, -1)[:, :n]


def interval(x):
    return np.percentile(x, [2.5, 97.5], axis=0)


def skill_bars(ax, daily, title, best, color, split=None):
    """Error removed compared with the naive forecast, in %. `best` is drawn in `color`. `split` = (model, value reached without the forecasts)."""
    draws = week_draws(len(daily))
    naive = daily["naive"].to_numpy()
    skill = {}
    for m in daily.columns.drop("naive"):
        e = daily[m].to_numpy()
        skill[m] = 100 * (1 - e.mean() / naive.mean()), interval(100 * (1 - e[draws].mean(1) / naive[draws].mean(1)))
    order = sorted(skill, key=lambda m: skill[m][0])
    for i, m in enumerate(order):
        v, (lo, hi) = skill[m]
        ax.bar(i, v, 0.86, color=color if m == best else GREY, ec=EDGE, lw=0.8)
        if split and m == split[0]:
            ax.bar(i, v - split[1], 0.86, bottom=split[1], color=tint(color, 0.45), ec=EDGE, lw=0.8)
        ax.errorbar(i, v, [[v - lo], [hi - v]], color="#333333", lw=1, capsize=2.5)
        ax.text(i, 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=9, color="white" if m == best else "#222222", fontweight="bold")
    ax.set_title(title, pad=8)
    ax.set(ylim=(0, 82), xlim=(-0.6, len(order) - 0.4), yticks=range(0, 81, 20))
    ax.set_xticks(range(len(order)), [NAMES.get(m, m) for m in order], rotation=38, ha="right", rotation_mode="anchor")
    ax.yaxis.tick_right()
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(True)
    return order, skill


def bracket(ax, i, j, y, text):
    ax.plot([i, i, j, j], [y - 1.5, y, y, y - 1.5], color="#555555", lw=1)
    ax.text((i + j) / 2, y + 0.7, text, ha="center", va="bottom", fontsize=9, style="italic", color="#444444")


def beats(daily, a, b):
    """The project's rule: Diebold-Mariano p < 0.05 and the 95% weekly-resampling interval above zero."""
    from scipy.stats import norm
    g = (daily[b] - daily[a]).to_numpy()
    p = 1 - norm.cdf(g.mean() / (g.std(ddof=1) / np.sqrt(len(g))))
    return p < 0.05 and interval(g[week_draws(len(g))].mean(1))[0] > 0


def error_by_hour(ax, P, T):
    truth = np.concatenate([T[y] for y in YEARS])
    draws = week_draws(len(truth), 1000)
    for m in ("lear", "tabpfn2", "chronos2", "mix"):
        c, mk = COLORS[m], MARKERS[m]
        e = np.abs(np.concatenate([P[m, y] for y in YEARS]) - truth)
        lo, hi = interval(np.stack([e[d].mean(0) for d in draws]))
        ax.fill_between(range(24), lo, hi, color=c, alpha=0.12, lw=0)
        ax.plot(range(24), e.mean(0), color=c, marker=mk, ms=5, mec="white", mew=0.6, lw=1.5, label=NAMES[m])
    ax.set(xlabel="Hour of the day", ylabel="Mean absolute error (€/MWh)", xlim=(-0.6, 23.6), ylim=(0, None))
    ax.set_xticks(range(0, 24, 4))
    ax.set_title("Error by hour, 2024 and 2025")
    ax.grid(True)
    ax.legend(loc="lower right", ncol=2)


def duel(ax, daily, year):
    x, y = daily["lear"], daily["mix"]
    win = y < x
    lim = (1, 400)
    assert min(x.min(), y.min()) > lim[0] and max(x.max(), y.max()) < lim[1]          # no day is cut off
    ax.plot(lim, lim, color="#444444", lw=0.9, ls="--")
    ax.scatter(x[~win], y[~win], s=13, color=ORANGE, alpha=0.55, lw=0, label=f"LEAR wins ({(~win).sum()})")
    ax.scatter(x[win], y[win], s=13, color=PURPLE, alpha=0.6, lw=0, label=f"Both AIs win ({win.sum()})")
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="LEAR, daily error (€/MWh)")
    ax.set_xticks([3, 10, 30, 100], ["3", "10", "30", "100"])
    ax.set_yticks([3, 10, 30, 100], ["3", "10", "30", "100"])
    ax.minorticks_off()
    ax.set_title(f"Each day of {year}")
    ax.grid(True)
    ax.legend(loc="upper left", handletextpad=0.1, borderpad=0.3)


def week(ax, low, first, kind, T, point, q, legend):
    """One week of forecasts, with the inputs known in advance below."""
    s = slice(first, first + 7)
    pos = MD.positions("2025-01-01", "2025-12-31")[s]
    t = pd.date_range(MD.days[pos[0]], periods=168, freq="h")
    ax.fill_between(t, q[s, :, 0].ravel(), q[s, :, -1].ravel(), color=tint(PURPLE, 0.3), lw=0, label="10%–90% interval")
    ax.plot(t, T[s].ravel(), color=REAL, lw=1.4, label="Real price")
    ax.plot(t, point[s].ravel(), color=PURPLE, lw=1.4, label="Forecast")
    ax.set_title(f"{kind} week of 2025 (error {np.abs(point[s] - T[s]).mean():.1f} €/MWh)")
    ax.margins(x=0.01)
    ax.grid(True)
    ax.tick_params(labelbottom=False)
    low.plot(t, MD.covariates["load_fc"][pos].ravel() / 1000, color=GREEN, lw=1.3, label="Demand forecast")
    low.plot(t, MD.covariates["res_fc"][pos].ravel() / 1000, color=SKY, lw=1.3, label="Wind + solar forecast")
    low.set(ylim=(0, 85), yticks=[0, 40, 80])
    low.grid(True)
    low.xaxis.set_major_locator(mdates.DayLocator())
    low.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    if legend:
        ax.set_ylabel("Price (€/MWh)")
        low.set_ylabel("GW")


def main():
    P, T = stage.all_points()
    daily = {y: pd.DataFrame({m: np.abs(P[m, y] - T[y]).mean(1) for m in NAMES}) for y in YEARS}
    fc = forecasts.load_all()
    get = lambda m: np.abs(points(fc[fc.model == m]) - T[2025]).mean(1)
    tuned = pd.DataFrame({"naive": daily[2025]["naive"], "Zero-shot": daily[2025]["chronos2"],
                          **{f"Tuned, {k} mo.": get(f"chronos2_ft_{k}m") for k in (3, 12, 48)}})
    price_only = 100 * (1 - get("chronos2_zs_univariate").mean() / tuned["naive"].mean())

    fig = plt.figure(figsize=(W, H))
    panel(fig, 0.15, 8.25, 10.7, 3.7, "a")
    panel(fig, 0.15, 4.4, 10.7, 3.7, "b")
    panel(fig, 0.15, 0.15, 10.7, 4.1, "c")

    for k, y in enumerate(YEARS):
        ax = axes(fig, 0.6 + 3.45 * k, 9.2, 2.6, 2.3)
        order, skill = skill_bars(ax, daily[y], f"All models, {y}", "mix", PURPLE)
        if not beats(daily[y], "mix", order[-2]):
            bracket(ax, len(order) - 2, len(order) - 1, max(skill[m][1][1] for m in order[-2:]) + 4, "n.s.")
    ax = axes(fig, 7.5, 9.2, 2.6, 2.3)
    skill_bars(ax, tuned, "Chronos-2 only, 2025", "Zero-shot", COLORS["chronos2"], ("Zero-shot", price_only))
    ax.set_ylabel("Error removed vs. naive (%)", fontweight="bold")
    ax.yaxis.set_label_position("right")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=c, ec=EDGE, lw=0.6) for c in (COLORS["chronos2"], tint(COLORS["chronos2"], 0.45))],
              labels=["Past prices only", "+ demand, wind, solar"], loc="upper left", frameon=False, fontsize=8,
              handlelength=1, handleheight=1, bbox_to_anchor=(-0.04, 1.03), ncol=2, columnspacing=0.9, handletextpad=0.4)

    error_by_hour(axes(fig, 0.85, 4.95, 3.9, 2.7), P, T)
    for k, y in enumerate(YEARS):
        ax = axes(fig, 5.45 + 2.75 * k, 5.1, 2.4, 2.4)
        duel(ax, daily[y], y)
        if k == 0:
            ax.set_ylabel("Both AIs, daily error (€/MWh)")
        else:
            ax.tick_params(labelleft=False)

    both = [forecasts.load_all().query("model == 'chronos2_zs_covariates'"), pd.read_parquet(stage.RESULTS / "second_year/tabpfn2_2025.parquet")]
    q = np.mean([f.sort_values(["day", "hour"])[config.QCOLS].to_numpy().reshape(-1, 24, 9) for f in both], axis=0)
    monday = np.flatnonzero(MD.days[MD.positions("2025-01-01", "2025-12-31")].day_of_week == 0)
    monday = monday[monday + 7 <= len(q)]
    e = np.array([daily[2025]["mix"][i:i + 7].mean() for i in monday])
    rank = monday[e.argsort()]
    for k, (first, kind) in enumerate(((rank[len(rank) // 2], "A typical"), (rank[-1], "The hardest"))):
        x = 0.95 + 5.05 * k
        top = axes(fig, x, 1.95, 4.55, 1.75)
        low = axes(fig, x, 0.95, 4.55, 0.75, sharex=top)
        week(top, low, first, kind, T[2025], P["mix", 2025], q, k == 0)
    handles = [h for a in (top, low) for h in a.get_legend_handles_labels()[0]]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 0.42 / H), ncol=5, frameon=False)

    for ext in ("png", "pdf"):
        out = config.FIG_DIR / "story" / f"29_paper_style.{ext}"
        fig.savefig(out, dpi=220, facecolor="white")
        print("Saved", out)
    for y in YEARS:
        print(y, daily[y].mean().round(2).to_dict(), "beats TabPFN-2:", beats(daily[y], "mix", "tabpfn2"))
    print("price only", round(price_only, 1), "tuned", tuned.mean().round(2).to_dict(), "median/hardest week", np.median(e).round(2), e.max().round(2))


if __name__ == "__main__":
    main()
