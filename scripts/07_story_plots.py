"""Step 7 (CPU): shareable charts that tell the story of the results. No gridlines, one message per chart.

    python scripts/07_story_plots.py            # writes results/DE_RECENT/figures/story/*.png

Needs the forecasts from steps 2-4. Every number in a title is computed from the data.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import gaussian_kde

from epf import config, data, forecasts

INK, MUTED, FAINT = "#191919", "#666666", "#d9d9d9"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#a3a3a3"      # Chronos-2, LEAR, everything else
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])

ZS, LEAR, NAIVE = "chronos2_zs_covariates", "lear", "naive"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 12,
    "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": FAINT, "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
})


def canvas(title: str, subtitle: str, height: float = 5.6, note: str = ""):
    """A figure with a left-aligned title, a subtitle and a source line."""
    fig, ax = plt.subplots(figsize=(9, height))
    fig.subplots_adjust(left=0.09, right=0.95, top=1 - 1.15 / height, bottom=0.95 / height)
    fig.text(0.05, 1 - 0.42 / height, title, fontsize=18, fontweight="bold", va="center")
    fig.text(0.05, 1 - 0.80 / height, subtitle, fontsize=12, color=MUTED, va="center")
    fig.text(0.05, 0.22 / height, "Data: Bundesnetzagentur | SMARD.de (CC BY 4.0). German day-ahead electricity market.",
             fontsize=9, color=MUTED, va="center")
    fig.text(0.95, 0.22 / height, note, fontsize=9, color=MUTED, va="center", ha="right")
    return fig, ax


def save(fig, name: str) -> None:
    out = config.FIG_DIR / "story"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Saved {out / name}.png")


def kde(x: np.ndarray, grid: np.ndarray, bandwidth: float) -> np.ndarray:
    """Gaussian KDE with the bandwidth in EUR/MWh (the automatic one over-smooths these heavy tails)."""
    return gaussian_kde(x, bw_method=bandwidth / x.std(ddof=1))(grid)


def error_density(point: pd.DataFrame, actual: pd.Series, year: str) -> None:
    """Kernel density of the hourly forecast errors."""
    err = point.sub(actual, axis=0)
    within = (err.abs() <= 10).mean() * 100
    fig, ax = canvas("Chronos-2 is close to the real price more often",
                     f"Distribution of hourly forecast errors in {year}. A taller peak at zero is better.",
                     note="Errors beyond ±€80 are not shown.")
    grid = np.linspace(-80, 80, 600)
    for m, c in ((NAIVE, GRAY), (LEAR, ORANGE), (ZS, BLUE)):
        y = kde(err[m].to_numpy(), grid, 2.5)
        ax.fill_between(grid, y, color=c, alpha=0.10, lw=0)
        ax.plot(grid, y, color=c, lw=2)
    top = ax.get_ylim()[1]
    ax.set(xlim=(-80, 80), ylim=(0, top), yticks=[], xlabel="Forecast minus real price (€/MWh)")
    ax.set_xticks([-60, -30, 0, 30, 60], ["−60", "−30", "0", "+30", "+60"])
    ax.text(0.665, 0.95, "Hours within €10 of the real price", transform=ax.transAxes, fontsize=11, color=MUTED)
    rows = ((ZS, BLUE, "Chronos-2 (zero-shot)"), (LEAR, ORANGE, "LEAR (classic model)"), (NAIVE, GRAY, "Copy past prices"))
    for i, (m, c, name) in enumerate(rows):
        y = 0.87 - 0.08 * i
        ax.plot([0.665, 0.695], [y + 0.012] * 2, color=c, lw=3, transform=ax.transAxes)
        ax.text(0.71, y, name, transform=ax.transAxes, fontsize=11.5)
        ax.text(1.0, y, f"{within[m]:.0f}%", transform=ax.transAxes, ha="right", fontsize=11.5, fontweight="bold")
    save(fig, "1_error_density")


def price_ridgeline(price: pd.Series) -> None:
    """One price density per year, stacked: how the market itself changed."""
    years = list(range(2019, 2026))
    neg = {y: int((price[price.index.year == y] < 0).sum()) for y in years}
    fig, ax = canvas("The market these models must predict keeps changing",
                     "Distribution of hourly electricity prices, by year", height=7,
                     note="Prices outside −€100 to €500 are not shown.")
    fig.subplots_adjust(left=0.13, right=0.84)
    grid = np.linspace(-100, 500, 900)
    dens = {y: kde(price[price.index.year == y].to_numpy(), grid, 5.0) for y in years}
    # equal heights: each year is scaled to its own peak, so compare position and width, not height
    for i, y in enumerate(years):
        base = len(years) - 1 - i
        d = dens[y] / dens[y].max() * 1.35
        c = ORANGE if y == 2022 else BLUE
        ax.fill_between(grid, base, base + d, color="white", lw=0, zorder=2 * i)
        ax.fill_between(grid, base, base + d, color=c, alpha=0.28, lw=0, zorder=2 * i)
        ax.plot(grid, base + d, color=c, lw=1.8, zorder=2 * i + 1)
        ax.text(-112, base + 0.08, str(y), ha="right", fontsize=12.5, fontweight="bold")
        ax.text(1.13, base + 0.08, f"{neg[y]}", ha="right", fontsize=12.5, transform=ax.get_yaxis_transform())
    ax.text(1.13, len(years) - 0.35, "Hours\nbelow €0", ha="right", fontsize=11, color=MUTED, transform=ax.get_yaxis_transform())
    ax.text(205, 3.12, "Energy crisis", fontsize=12, zorder=50)
    ax.plot([0, 0], [0, len(years) + 0.35], color=MUTED, lw=1, ls=(0, (6, 4)), zorder=49)
    ax.set(xlim=(-100, 500), ylim=(0, len(years) + 0.4), yticks=[], xlabel="Price (€/MWh). Each year is scaled to the same height.")
    ax.set_xticks([0, 100, 200, 300, 400])
    save(fig, "2_price_ridgeline")


def renewables_density(raw: pd.DataFrame, year: str) -> None:
    """2D kernel density of price against the wind + solar forecast."""
    d = raw.loc[year]
    x, y = d["res_fc"].to_numpy() / 1000, d["price"].to_numpy()
    lo, hi = -60, 260
    shown = np.mean((y >= lo) & (y <= hi)) * 100
    fig, ax = canvas("More wind and sun, lower prices",
                     f"Every hour of {year}. Darker means more hours.",
                     note=f"{100 - shown:.1f}% of hours fall outside the price range shown.")
    gx, gy = np.meshgrid(np.linspace(0, np.ceil(x.max()), 160), np.linspace(lo, hi, 160))
    z = gaussian_kde(np.vstack([x, np.clip(y, lo - 40, hi + 40)]), bw_method=0.16)(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    levels = np.quantile(z[z > z.max() * 0.004], np.linspace(0, 1, 13))
    ax.contourf(gx, gy, z, levels=np.unique(np.r_[levels, z.max() * 1.001]), cmap=BLUES)
    bins = pd.cut(d["res_fc"] / 1000, np.arange(0, 75, 5))
    med = d["price"].groupby(bins, observed=True).agg(["median", "size"])
    med = med[med["size"] >= 50]
    ax.plot([b.mid for b in med.index], med["median"], color=ORANGE, lw=2.5, marker="o", ms=7, mec="white", mew=1.5)
    ax.annotate("Typical (median) price", (med.index[2].mid, med["median"].iloc[2]), (20, 205), fontsize=11.5,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.axhline(0, color=MUTED, lw=1, ls=(0, (6, 4)))
    ax.set(xlim=(0, gx.max()), ylim=(lo, hi), xlabel="Wind + solar forecast (GW)", ylabel="Price (€/MWh)")
    ax.set_yticks([0, 100, 200])
    save(fig, "3_renewables_density")


def daily_duel(point: pd.DataFrame, actual: pd.Series, year: str) -> None:
    """Each day as a dot: LEAR's error against Chronos-2's error."""
    d = point.sub(actual, axis=0).abs().groupby("day").mean()
    win = d[ZS] < d[LEAR]
    fig, ax = canvas(f"Chronos-2 beat the classic model on {win.mean() * 100:.0f}% of days",
                     f"Each dot is one day of {year}. Below the line, Chronos-2 was closer to the real prices.", height=6.6)
    lim = (2, 130)
    ax.plot(lim, lim, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
    for mask, c in ((~win, ORANGE), (win, BLUE)):
        ax.scatter(d.loc[mask, LEAR], d.loc[mask, ZS], s=46, color=c, alpha=0.75, edgecolor="white", lw=0.8, zorder=2)
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="LEAR: average error that day (€/MWh, log scale)",
           ylabel="Chronos-2: average error (€/MWh, log scale)")
    ticks = [3, 5, 10, 20, 50, 100]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        axis.set_major_formatter(matplotlib.ticker.FixedFormatter([str(t) for t in ticks]))
        axis.set_minor_locator(matplotlib.ticker.NullLocator())
    for y, c, t in ((0.93, ORANGE, f"LEAR closer: {(~win).sum()} days"), (0.87, BLUE, f"Chronos-2 closer: {win.sum()} days")):
        ax.scatter([0.03], [y], s=60, color=c, transform=ax.transAxes)
        ax.text(0.055, y, t, transform=ax.transAxes, va="center", fontsize=12)
    worst = d[ZS].idxmax()
    ax.annotate(f"{pd.Timestamp(worst):%-d %B}: price spike", (d.loc[worst, LEAR], d.loc[worst, ZS]), (-14, 0),
                textcoords="offset points", ha="right", va="center", fontsize=11)
    save(fig, "4_daily_duel")


def inputs_vs_training(point: pd.DataFrame, actual: pd.Series, year: str) -> None:
    """Dot plot of the mean absolute error of every Chronos-2 version, with LEAR as the reference."""
    mae = point.sub(actual, axis=0).abs().mean()
    rows = [("chronos2_zs_univariate", "Past prices only", GRAY),
            (ZS, "+ demand, wind, solar forecasts", BLUE),
            ("chronos2_ft_3m", "+ fine-tuned on 3 months", GRAY),
            ("chronos2_ft_12m", "+ fine-tuned on 12 months", GRAY),
            ("chronos2_ft_48m", "+ fine-tuned on 48 months", GRAY)]
    rows = [r for r in rows if r[0] in mae]
    fig, ax = canvas("Better inputs helped. Fine-tuning didn't.",
                     f"Average error of Chronos-2 in {year} (€/MWh). Lower is better.", height=5.2)
    fig.subplots_adjust(left=0.36, bottom=0.10)
    for i, (m, name, c) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([0, mae[m]], [y, y], color=c, lw=2, alpha=0.45, solid_capstyle="butt")
        ax.scatter(mae[m], y, s=150, color=c, edgecolor="white", lw=2, zorder=3)
        ax.text(20.5, y, f"{mae[m]:.1f}", va="center", ha="right", fontsize=13.5, fontweight="bold" if m == ZS else "normal")
        ax.text(-0.4, y, name, va="center", ha="right", fontsize=12.5, fontweight="bold" if m == ZS else "normal")
    ax.axvline(mae[LEAR], color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.text(mae[LEAR] + 0.25, len(rows) - 0.45, f"LEAR (classic model): {mae[LEAR]:.1f}", fontsize=11, color=MUTED, va="center")
    ax.set(xlim=(0, 20.5), ylim=(-0.6, len(rows) - 0.2), yticks=[], xticks=[])
    ax.spines["bottom"].set_visible(False)
    save(fig, "5_inputs_vs_training")


def spike_day(fc: pd.DataFrame) -> None:
    """The day with the highest price: what everyone missed."""
    a = fc[fc["model"] == ZS]
    day = a.loc[a["actual"].idxmax(), "day"]
    z, l = (fc[(fc["model"] == m) & (fc["day"] == day)].sort_values("hour") for m in (ZS, LEAR))
    peak = z.loc[z["actual"].idxmax()]
    fig, ax = canvas(f"The day every model got wrong: {pd.Timestamp(day):%-d %B %Y}",
                     f"The price reached €{peak['actual']:.0f}. Chronos-2 expected €{peak['point']:.0f} for that hour.")
    h = z["hour"]
    ax.fill_between(h, z["q0.1"], z["q0.9"], color=BLUE, alpha=0.16, lw=0)
    ax.plot(h, l["point"], color=ORANGE, lw=2)
    ax.plot(h, z["point"], color=BLUE, lw=2)
    ax.plot(h, z["actual"], color=INK, lw=2.6)
    ax.scatter(peak["hour"], peak["actual"], s=70, color=INK, edgecolor="white", lw=2, zorder=5)
    ax.set(xlim=(0, 23), ylim=(0, peak["actual"] * 1.08), ylabel="Price (€/MWh)", xlabel="Hour of the day")
    ax.set_xticks([0, 6, 12, 18], ["00:00", "06:00", "12:00", "18:00"])
    ax.tick_params(axis="x", pad=10)
    ax.set_yticks([0, 200, 400, 600])
    for y, c, t, w in ((0.95, INK, "Real price", 3), (0.88, ORANGE, "LEAR", 3), (0.81, BLUE, "Chronos-2 (zero-shot)", 3),
                       (0.74, BLUE, "Chronos-2's 80% range", 9)):
        ax.plot([0.02, 0.05], [y, y], color=c, lw=w, alpha=0.2 if w == 9 else 1, transform=ax.transAxes, solid_capstyle="butt")
        ax.text(0.065, y, t, transform=ax.transAxes, va="center", fontsize=11.5)
    save(fig, "6_spike_day")


def typical_week(point: pd.DataFrame, actual: pd.Series) -> None:
    """Every approach against the real price, in the week whose error is closest to the median week."""
    rows = [(NAIVE, "Copy past prices", GRAY), (LEAR, "LEAR (classic model)", ORANGE),
            (ZS, "Chronos-2 (zero-shot)", BLUE), ("chronos2_ft_12m", "Chronos-2, fine-tuned on 12 months", BLUE)]
    rows = [r for r in rows if r[0] in point]
    # pick the week by the average error of all approaches shown, so it favours none of them
    err = point[[m for m, _, _ in rows]].sub(actual, axis=0).abs()
    monday = pd.to_datetime(err.index.get_level_values("day")).to_period("W-SUN").start_time
    weekly = err.groupby(monday).mean()[err.groupby(monday).size() == 168].mean(axis=1)
    week = (weekly - weekly.median()).abs().idxmin()
    sel = monday == week
    real, x = actual[sel].to_numpy(), np.arange(168)
    end = week + pd.Timedelta(days=6)

    height = 8.6
    fig, first = canvas("Each approach against the real price",
                        f"A typical week: {week:%-d %B} to {end:%-d %B %Y}. The shaded gap is the error.", height=height)
    first.remove()
    axes = fig.subplots(len(rows), 1, sharex=True, sharey=True,
                        gridspec_kw=dict(left=0.09, right=0.95, top=1 - 1.55 / height, bottom=0.85 / height, hspace=0.42))
    for ax, (m, name, c) in zip(axes, rows):
        pred = point.loc[sel, m].to_numpy()
        ax.fill_between(x, real, pred, color=c, alpha=0.22, lw=0)
        ax.plot(x, real, color=INK, lw=1.6)
        ax.plot(x, pred, color=c, lw=2)
        ax.text(0, 1.06, name, transform=ax.transAxes, fontsize=12.5, fontweight="bold")
        ax.text(1, 1.06, f"average error €{np.abs(pred - real).mean():.1f}", transform=ax.transAxes, ha="right", fontsize=12)
        ax.set(xlim=(0, 167))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, integer=True))
        ax.spines["bottom"].set_visible(ax is axes[-1])
    axes[-1].set_xticks(np.arange(12, 168, 24), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    fig.supylabel("Price (€/MWh)", x=0.018, fontsize=12, color=MUTED)
    y = 1 - 1.12 / height
    for x0, c, t in ((0.05, INK, "Real price"), (0.19, MUTED, "Forecast (coloured line)")):
        if c == INK:
            fig.add_artist(plt.Line2D([x0, x0 + 0.025], [y, y], color=c, lw=2.5))
            fig.text(x0 + 0.033, y, t, va="center", fontsize=11.5)
        else:
            for k, col in enumerate((GRAY, ORANGE, BLUE)):
                fig.add_artist(plt.Line2D([x0 + 0.014 * k, x0 + 0.014 * k + 0.011], [y, y], color=col, lw=2.5))
            fig.text(x0 + 0.05, y, "Forecast", va="center", fontsize=11.5)
    save(fig, "7_typical_week")
    print(f"week {week.date()}: mean error {weekly[week]:.2f}, median week {weekly.median():.2f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--market", default="DE_RECENT")
    config.use_market(parser.parse_args().market)
    year = config.TEST_START[:4]
    raw = data.download_market(config.MARKET)
    fc = forecasts.load_all()
    fc = fc[~fc["model"].str.endswith("_quick")]
    point = fc.pivot(index=["day", "hour"], columns="model", values="point")
    actual = fc[fc["model"] == ZS].set_index(["day", "hour"])["actual"]

    error_density(point, actual, year)
    price_ridgeline(raw["price"])
    renewables_density(raw, year)
    daily_duel(point, actual, year)
    inputs_vs_training(point, actual, year)
    spike_day(fc)
    typical_week(point, actual)


if __name__ == "__main__":
    main()
