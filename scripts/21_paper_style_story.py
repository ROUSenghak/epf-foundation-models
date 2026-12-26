"""The 24 story figures again, in the figure style of the Chronos-2 paper (see 20_paper_style.py for the style).

    PYTHONPATH=src python scripts/21_paper_style_story.py          # all figures and captions.md
    PYTHONPATH=src python scripts/21_paper_style_story.py 4 20     # only some figures

Writes results/DE_RECENT/figures/paper_style/<same name>.png and .pdf. The originals in figures/story/ are not touched.
Titles are neutral, as in a paper: the message is in captions.md, and every number there is computed from the data.
Data and models are the same as in 07, 08, 14 and 15. Error bars and bands are 95% intervals from resampling whole weeks.
Uses 2018-2025 only (2026 is the sealed test).
"""
import importlib.util
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LightSource, LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from scipy.ndimage import gaussian_filter
from scipy.stats import gaussian_kde
from sklearn.linear_model import Lasso, LassoLarsIC

from epf import baselines, config, forecasts


def script(name):
    spec = importlib.util.spec_from_file_location(name[:2], Path(__file__).with_name(name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


landscape = script("08_price_landscape.py").landscape
base = script("20_paper_style.py")                          # imported last: it sets the plot style
stage, MD, YEARS, points, kde = base.stage, base.MD, base.YEARS, base.points, base.stage.kde
interval, week_draws = base.interval, base.week_draws
PURPLE, LILAC, GREY, EDGE, ORANGE, GREEN, SKY = base.PURPLE, base.LILAC, base.GREY, base.EDGE, base.ORANGE, base.GREEN, base.SKY
REAL, PRED, BAND, BLUE, MID, INK, MUTED = base.REAL, base.PRED, base.BAND, "#0072b2", "#7f7f7f", "#222222", "#555555"
PURPLES = LinearSegmentedColormap.from_list("purples", ["#ffffff", "#e9e1f1", "#cdbce0", "#b49bcc", "#916cb4", "#6a4691", "#3f2560"])
NAMES = {"naive": "Naive", "dnn": "DNN", "lear": "LEAR", "chronos2": "Chronos-2", "tabpfn2": "TabPFN-2", "mix": "Both AIs"}
COLORS = {"naive": MID, "dnn": BLUE, "lear": ORANGE, "chronos2": LILAC, "tabpfn2": GREEN, "mix": PURPLE}
MARKERS = {"lear": "o", "tabpfn2": "^", "chronos2": "d", "mix": "D"}
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
OUT = config.FIG_DIR / "paper_style"
SOURCE = "Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market."

P, T = stage.all_points()
TRUTH = np.vstack([T[y] for y in YEARS])
both = lambda m: np.vstack([P[m, y] for y in YEARS])
POS = {y: MD.positions(f"{y}-01-01", f"{y}-12-31") for y in YEARS}
DAYS = MD.days[np.concatenate(list(POS.values()))]
FC = forecasts.load_all()
CH25 = {m: points(FC[FC.model == m]) for m in ("chronos2_zs_univariate", "chronos2_ft_3m", "chronos2_ft_12m", "chronos2_ft_48m")}


# ---------------------------------------------------------------- helpers

def sheet(w, h, boxes=None):
    """A figure of w x h inches with rounded panels. boxes = [(x, y, w, h)], lettered a, b, ... when there are several."""
    fig = plt.figure(figsize=(w, h))
    boxes = boxes or [(0.08, 0.08, w - 0.16, h - 0.16)]
    for letter, (x, y, bw, bh) in zip("abcdef", boxes):
        fig.add_artist(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0,rounding_size=0.16", fc="none", ec=MUTED, lw=1.1,
                                      transform=fig.dpi_scale_trans))
        if len(boxes) > 1:
            fig.text((x + 0.09) / w, (y + bh - 0.09) / h, letter, fontsize=13, fontweight="bold", va="top")
    return fig


def place(fig, left, bottom, right, top, **kw):
    """Axes from their edges, in inches from the lower left corner."""
    w, h = fig.get_size_inches()
    return fig.add_axes((left / w, bottom / h, (right - left) / w, (top - bottom) / h), **kw)


def ci(daily):
    """95% interval of the mean of a daily series."""
    daily = np.asarray(daily)
    return interval(daily[week_draws(len(daily))].mean(1))


def bars(ax, x, value, daily, color, width=0.84, fmt="{:.1f}", light=False):
    lo, hi = ci(daily)
    ax.bar(x, value, width, color=color, ec=EDGE, lw=0.8)
    ax.errorbar(x, value, [[value - lo], [hi - value]], color="#333333", lw=1, capsize=2.5)
    ax.text(x, 0.35, fmt.format(value), ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="white" if light else INK)
    return hi


def right_axis(ax, label=None):
    ax.yaxis.tick_right()
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(True)
    if label:
        ax.set_ylabel(label, fontweight="bold")
        ax.yaxis.set_label_position("right")


def slanted(ax, names):
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right", rotation_mode="anchor")


def signed(ax, axis, ticks, unit=""):
    getattr(ax, f"set_{axis}ticks")(ticks, [("+" if t > 0 else "−" if t < 0 else "") + f"{abs(t)}{unit}" for t in ticks])


def eur(v):
    """Rounded euros with a real minus sign, and no minus zero."""
    v = int(round(float(v)))
    return f"−€{-v}" if v < 0 else f"€{v}"


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- figures: each returns (bold sentence, rest of the caption)

def f1_error_density():
    err = {m: (P[m, 2025] - T[2025]).ravel() for m in ("naive", "lear", "chronos2")}
    near = {m: 100 * (np.abs(e) <= 10).mean() for m, e in err.items()}
    fig = sheet(6.6, 4.1)
    ax = place(fig, 0.85, 0.75, 6.25, 3.6)
    grid = np.linspace(-80, 80, 600)
    for m, c in (("naive", MID), ("lear", ORANGE), ("chronos2", PURPLE)):
        d = kde(err[m], grid, 2.5)
        ax.fill_between(grid, d, color=c, alpha=0.12, lw=0)
        ax.plot(grid, d, color=c, lw=1.7, label=f"{NAMES[m]} ({near[m]:.0f}%)")
    ax.set(xlim=(-80, 80), ylim=(0, None), xlabel="Forecast minus real price (€/MWh)", ylabel="Density")
    signed(ax, "x", [-60, -30, 0, 30, 60])
    ax.set_title("Hourly forecast errors, 2025")
    ax.grid(True)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], title="Within €10 of the real price", title_fontsize=8.5, loc="upper right")
    save(fig, "1_error_density")
    assert near["chronos2"] > near["lear"] > near["naive"]
    return ("Chronos-2 is close to the real price more often.",
            f"Kernel density of the hourly errors in 2025. Zero-shot Chronos-2 is within €10/MWh of the real price in {near['chronos2']:.0f}% of "
            f"hours, against {near['lear']:.0f}% for LEAR and {near['naive']:.0f}% for the naive forecast. Errors beyond ±€80 are not shown.")


def f2_price_ridgeline():
    years = list(range(2019, 2026))
    price = {y: MD.price[MD.days.year == y].ravel() for y in years}
    neg = {y: int((v < 0).sum()) for y, v in price.items()}
    fig = sheet(6.6, 5.2)
    ax = place(fig, 0.85, 0.75, 5.45, 4.7)
    grid = np.linspace(-100, 500, 900)
    for i, y in enumerate(years):
        b, d = len(years) - 1 - i, kde(price[y], grid, 5.0)
        d, c = d / d.max() * 1.35, ORANGE if y == 2022 else PURPLE
        ax.fill_between(grid, b, b + d, color="white", lw=0, zorder=2 * i + 2)
        ax.fill_between(grid, b, b + d, color=c, alpha=0.3, lw=0, zorder=2 * i + 2)
        ax.plot(grid, b + d, color=c, lw=1.4, zorder=2 * i + 3)
        ax.text(1.12, b + 0.08, f"{neg[y]}", ha="right", transform=ax.get_yaxis_transform())
    ax.text(1.12, len(years) - 0.35, "Hours\nbelow €0", ha="right", fontsize=8.5, color=MUTED, transform=ax.get_yaxis_transform())
    ax.text(215, 3.13, "Energy crisis", fontsize=8.5, zorder=50)
    ax.axvline(0, color="#444444", lw=0.9, ls="--", zorder=49)
    ax.set(xlim=(-100, 500), ylim=(0, len(years) + 0.4), xlabel="Price (€/MWh)")
    ax.set_yticks(range(len(years)), years[::-1])
    ax.set_title("Hourly prices by year")
    ax.grid(True, axis="x")
    save(fig, "2_price_ridgeline")
    return ("The market these models must predict keeps changing.",
            f"Kernel density of hourly prices for each year. Every year is scaled to the same height, so compare position and width. "
            f"Orange marks 2022, the energy crisis. Hours with a negative price rose from {neg[2019]} in 2019 to {neg[2025]} in 2025. "
            f"Prices outside −€100 to €500 are not shown.")


def f3_renewables_density():
    x, y = MD.covariates["res_fc"][POS[2025]].ravel() / 1000, T[2025].ravel()
    lo, hi = -60, 260
    out = 100 * np.mean((y < lo) | (y > hi))
    fig = sheet(6.6, 4.4)
    ax = place(fig, 0.85, 0.75, 6.25, 3.9)
    gx, gy = np.meshgrid(np.linspace(0, np.ceil(x.max()), 160), np.linspace(lo, hi, 160))
    z = gaussian_kde(np.vstack([x, np.clip(y, lo - 40, hi + 40)]), bw_method=0.16)(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    levels = np.quantile(z[z > z.max() * 0.004], np.linspace(0, 1, 13))
    ax.contourf(gx, gy, z, levels=np.unique(np.r_[levels, z.max() * 1.001]), cmap=PURPLES)
    med = pd.Series(y).groupby(pd.cut(x, np.arange(0, 75, 5)), observed=True).agg(["median", "size"])
    med = med[med["size"] >= 50]
    ax.plot([b.mid for b in med.index], med["median"], color=ORANGE, lw=1.7, marker="o", ms=6, mec="white", mew=0.9)
    ax.axhline(0, color="#444444", lw=0.9, ls="--")
    ax.set(xlim=(0, gx.max()), ylim=(lo, hi), xlabel="Wind + solar forecast (GW)", ylabel="Price (€/MWh)")
    ax.set_title("Price against the wind and solar forecast, 2025")          # no grid: the palest contours would cut it
    ax.legend(handles=[Line2D([], [], color=ORANGE, marker="o", ms=6, mec="white", lw=1.7), Patch(fc="#916cb4"), Patch(fc="#e9e1f1")],
              labels=["Median price", "Many hours", "Few hours"], loc="upper right")
    save(fig, "3_renewables_density")
    return ("More wind and sun, lower prices.",
            f"Density of all hours of 2025; darker means more hours. The orange line is the median price in steps of 5 GW: it falls from "
            f"{eur(med['median'].iloc[0])} with almost no wind and sun to {eur(med['median'].iloc[-1])} at the windiest and sunniest hours. "
            f"{out:.1f}% of hours fall outside the price range shown.")


def f4_daily_duel():
    x, y = (np.abs(P[m, 2025] - T[2025]).mean(1) for m in ("lear", "chronos2"))
    win, lim = y < x, (2, 130)
    assert min(x.min(), y.min()) > lim[0] and max(x.max(), y.max()) < lim[1]
    fig = sheet(5.0, 5.1)
    ax = place(fig, 0.85, 0.75, 4.65, 4.55)
    ax.plot(lim, lim, color="#444444", lw=0.9, ls="--")
    ax.scatter(x[~win], y[~win], s=17, color=MID, alpha=0.55, lw=0, label=f"LEAR wins ({(~win).sum()})")
    ax.scatter(x[win], y[win], s=17, color=PURPLE, alpha=0.65, lw=0, label=f"Chronos-2 wins ({win.sum()})")
    k = int(y.argmax())
    ax.annotate(f"{MD.days[POS[2025][k]]:%-d %B}", (x[k], y[k]), (-7, 0), textcoords="offset points", ha="right", va="center", fontsize=8.5)
    t = [3, 5, 10, 20, 50, 100]
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="LEAR, daily error (€/MWh)", ylabel="Chronos-2, daily error (€/MWh)")
    ax.set_xticks(t, t)
    ax.set_yticks(t, t)
    ax.minorticks_off()
    ax.set_title("Each day of 2025")
    ax.grid(True)
    ax.legend(loc="upper left", handletextpad=0.1)
    save(fig, "4_daily_duel")
    return (f"Chronos-2 beats LEAR on {100 * win.mean():.0f}% of days.",
            f"Each point is one day of 2025. Below the dashed line, zero-shot Chronos-2 has the lower mean absolute error. Both axes are "
            f"logarithmic. The largest error of Chronos-2 is on {MD.days[POS[2025][k]]:%-d %B}, the day of the price spike in Figure 6.")


def f5_inputs_vs_training():
    e = {"Past prices only": CH25["chronos2_zs_univariate"], "+ demand, wind, solar": P["chronos2", 2025],
         **{f"+ tuned, {k} months": CH25[f"chronos2_ft_{k}m"] for k in (3, 12, 48)}}
    e = {n: np.abs(p - T[2025]).mean(1) for n, p in e.items()}
    lear = np.abs(P["lear", 2025] - T[2025]).mean()
    fig = sheet(5.6, 4.2)
    ax = place(fig, 0.75, 1.15, 4.65, 3.7)
    for i, (n, d) in enumerate(e.items()):
        bars(ax, i, d.mean(), d, PURPLE if i == 1 else GREY, light=i == 1)
    ax.axhline(lear, color=ORANGE, lw=1.4, ls="--", label=f"LEAR ({lear:.1f})")
    ax.set(xlim=(-0.6, 4.6), ylim=(0, 21), yticks=range(0, 21, 5))
    slanted(ax, list(e))
    right_axis(ax, "Mean absolute error (€/MWh)")
    ax.set_title("Chronos-2, 2025", fontweight="bold")
    ax.legend(loc="upper center", frameon=False)
    save(fig, "5_inputs_vs_training")
    v = [d.mean() for d in e.values()]
    return ("Better inputs helped, fine-tuning did not.",
            f"Mean absolute error of Chronos-2 in 2025; lower is better. Adding the demand, wind and solar forecasts cuts the error from "
            f"{v[0]:.1f} to {v[1]:.1f} €/MWh, below LEAR (dashed line). The three fine-tuned versions use the same inputs and reach "
            f"{v[2]:.1f}, {v[3]:.1f} and {v[4]:.1f}. Error bars are 95% intervals from resampling whole weeks.")


def f6_spike_day():
    k = int(T[2025].max(1).argmax())
    f = FC[(FC.model == "chronos2_zs_covariates") & (FC.day == MD.days[POS[2025][k]])].sort_values("hour")
    real, point, lear, h = T[2025][k], P["chronos2", 2025][k], P["lear", 2025][k], np.arange(24)
    top = int(real.argmax())
    fig = sheet(6.6, 4.1)
    ax = place(fig, 0.85, 0.75, 6.25, 3.6)
    ax.fill_between(h, f["q0.1"], f["q0.9"], color=BAND, lw=0, label="10%–90% interval")
    ax.plot(h, lear, color=MID, lw=1.5, ls="--", label="LEAR")
    ax.plot(h, point, color=PRED, lw=1.6, label="Chronos-2")
    ax.plot(h, real, color=REAL, lw=1.8, label="Real price")
    ax.set(xlim=(-0.3, 23.3), ylim=(0, real.max() * 1.08), xlabel="Hour of the day", ylabel="Price (€/MWh)")
    ax.set_xticks(range(0, 24, 4))
    ax.set_title(f"{MD.days[POS[2025][k]]:%-d %B %Y}")
    ax.grid(True)
    hd, lb = ax.get_legend_handles_labels()
    ax.legend(hd[::-1], lb[::-1], loc="upper left")
    save(fig, "6_spike_day")
    return ("The day every model got wrong.",
            f"Real price and forecasts on {MD.days[POS[2025][k]]:%-d %B %Y}, the day with the highest price of the year. The price reached "
            f"€{real[top]:.0f}/MWh; Chronos-2 expected €{point[top]:.0f} and LEAR €{lear[top]:.0f} for that hour.")


def f7_typical_week():
    y, real = 2025, T[2025]
    daily = np.mean([np.abs(P[m, y] - real).mean(1) for m in NAMES], axis=0)
    days = MD.days[POS[y]]
    starts = [i for i in range(len(days) - 6) if days[i].weekday() == 0]
    weekly = np.array([daily[i:i + 7].mean() for i in starts])
    i = starts[np.abs(weekly - np.median(weekly)).argmin()]
    truth, x = real[i:i + 7].ravel(), np.arange(168)
    fig = sheet(9.6, 6.7)
    axes, week = [], {}
    for n, m in enumerate(NAMES):
        r, c = divmod(n, 2)
        ax = place(fig, 0.85 + 4.4 * c, 4.75 - 1.95 * r, 4.85 + 4.4 * c, 6.1 - 1.95 * r, **({"sharey": axes[0]} if axes else {}))
        axes.append(ax)
        pred = P[m, y][i:i + 7].ravel()
        week[m] = np.abs(pred - truth).mean()
        ax.fill_between(x, truth, pred, color=BAND, lw=0, label="Error")
        ax.plot(x, truth, color=REAL, lw=1.3, label="Real price")
        ax.plot(x, pred, color=PRED, lw=1.3, label="Forecast")
        ax.set_title(f"{NAMES[m]} (error {week[m]:.1f} €/MWh)", fontweight="bold" if m == "mix" else "normal")
        ax.set(xlim=(-1, 168))
        ax.set_xticks(np.arange(0, 168, 24), WEEKDAYS)
        for t in ax.get_xticklabels():
            t.set_ha("left")
        ax.grid(True)
        if c == 0:
            ax.set_ylabel("Price (€/MWh)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[1:] + h[:1], l[1:] + l[:1], loc="center", bbox_to_anchor=(0.5, 0.33 / 6.7), ncol=3, frameon=False)
    save(fig, "7_typical_week")
    low = min(week, key=week.get)
    assert min(NAMES, key=lambda m: np.abs(P[m, y] - real).mean()) == "mix"
    return ("Each model against the real price in a typical week.",
            f"{days[i]:%-d %B} to {days[i + 6]:%-d %B %Y}. The week was chosen by rule: its error, averaged over all six models, is the closest to the "
            f"median week. Shading marks the error. In this single week {NAMES[low]} is best ({week[low]:.1f} €/MWh); over all of 2025 it is the "
            f"average of both AIs. “Both AIs” is the average of Chronos-2 and TabPFN-2.")


def f8_price_landscape():
    gx, gy, z = landscape(np.tile(np.arange(24), len(POS[2025])), MD.covariates["res_fc"][POS[2025]].ravel() / 1000, T[2025].ravel())
    fig = sheet(10.4, 4.9, [(0.08, 0.08, 5.0, 4.74), (5.2, 0.08, 5.12, 4.74)])
    ax = place(fig, 0.05, 0.1, 4.75, 4.6, projection="3d", computed_zorder=False)
    top, dark = np.nanmax(z), LinearSegmentedColormap.from_list("dark", PURPLES(np.linspace(0.25, 1, 32)))
    rgb = LightSource(300, 50).shade(np.where(np.isnan(z), np.nanmedian(z), z), cmap=dark, norm=Normalize(0, top), blend_mode="soft", vert_exag=0.06)
    ax.plot([0, 23, 23, 0, 0], [0, 0, 66, 66, 0], 0, color="#cccccc", lw=0.9, zorder=0)
    ax.plot_surface(gx, gy, z, facecolors=rgb, rcount=80, ccount=70, linewidth=0, antialiased=False, shade=False, zorder=1, rasterized=True)
    ax.view_init(elev=28, azim=-52)
    ax.set_box_aspect((1.25, 1.1, 0.85), zoom=0.86)
    ax.grid(False)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_visible(False)
        a.line.set_color("#999999")
        a.set_tick_params(pad=0, labelsize=8)
    ax.set(xlim=(0, 23), ylim=(66, 0), zlim=(min(-10, np.nanmin(z)), top * 1.02), xticks=[0, 6, 12, 18], yticks=[0, 20, 40, 60], zticks=[0, 50, 100, 150])
    ax.set_xlabel("Hour of the day", labelpad=2)
    ax.set_ylabel("Wind + solar (GW)", labelpad=2)
    ax.set_zlabel("Median price (€/MWh)", labelpad=0)
    fig.text(2.55 / 10.4, 4.5 / 4.9, "As a surface", ha="center", fontsize=10.5)
    ax = place(fig, 5.95, 0.75, 9.1, 4.35)
    im = ax.pcolormesh(gx, gy, np.ma.masked_invalid(z), cmap=PURPLES, vmin=0, vmax=top, shading="gouraud" if not np.isnan(z).any() else "nearest", rasterized=True)
    line = ax.contour(gx, gy, z, levels=[50, 100], colors="white", linewidths=1)
    ax.clabel(line, fmt="€%d", fontsize=8)
    ax.set(xlim=(0, 23), ylim=(0, 66), xlabel="Hour of the day", ylabel="Wind + solar forecast (GW)")
    ax.set_xticks(range(0, 24, 4))
    ax.set_title("As a map")
    ax.set_facecolor("#e2e2e2")
    cb = fig.colorbar(im, cax=place(fig, 9.3, 1.3, 9.42, 3.8), ticks=[0, 50, 100, 150])
    cb.set_label("Median price (€/MWh)")
    cb.outline.set_visible(False)
    fig.text(9.36 / 10.4, 0.98 / 4.9, "Grey: too\nfew hours", ha="center", va="center", fontsize=8, color=MUTED)
    save(fig, "8_price_landscape")
    noon = z[np.abs(gy[:, 0] - 53).argmin(), np.abs(gx[0] - 12.5).argmin()]
    r, c = np.unravel_index(np.nanargmax(z), z.shape)
    return ("The electricity price landscape.",
            f"Typical (locally weighted median) price in 2025 by hour of the day and wind + solar forecast, as a surface (a) and as a map (b). "
            f"The highest typical price is €{top:.0f}/MWh, around {round(gx[r, c]):02d}:00 with {gy[r, c]:.0f} GW of wind and sun. At midday with 53 GW it is about "
            f"{eur(noon)}. Combinations with fewer than 30 nearby hours are left out (grey in b).")


def f9_price_carpet():
    keep = MD.days >= "2019-01-01"
    days = MD.days[keep]
    smooth = pd.DataFrame(MD.price - MD.price.mean(1, keepdims=True), index=MD.days).rolling(15, center=True, min_periods=5).mean()[keep].to_numpy()
    summer = {y: MD.price[(MD.days.year == y) & MD.days.month.isin(range(4, 10))] for y in (2019, 2025)}
    gap = {y: 100 * (1 - v[:, 12:15].mean() / v.mean()) for y, v in summer.items()}
    fig = sheet(8.2, 4.1)
    ax = place(fig, 0.85, 0.6, 7.0, 3.6)
    cmap = LinearSegmentedColormap.from_list("div", ["#00395a", "#0072b2", "#8fc1de", "#f0f0f0", "#eeb28c", "#d55e00", "#6e3000"])
    im = ax.imshow(smooth.T, aspect="auto", origin="lower", cmap=cmap, vmin=-80, vmax=80, interpolation="bilinear", extent=[0, len(days), 0, 24])
    starts = [int(np.argmax(days.year == y)) for y in range(2019, 2026)]
    for s in starts[1:]:
        ax.axvline(s, color="white", lw=1)
    ax.set_xticks([s + 182 for s in starts], range(2019, 2026))
    ax.set_yticks(range(0, 25, 6))
    ax.set_ylabel("Hour of the day")
    ax.set_title("Price compared with the average of the same day")
    cb = fig.colorbar(im, cax=place(fig, 7.15, 1.0, 7.28, 3.2), ticks=[-80, -40, 0, 40, 80])
    cb.ax.set_yticklabels(["−80", "−40", "0", "+40", "+80"])
    cb.set_label("€/MWh")
    cb.outline.set_visible(False)
    save(fig, "9_price_carpet")
    return ("The sun is carving a hole in the middle of the day.",
            f"Hourly price minus the average price of the same day, smoothed over 15 days. Blue hours are cheaper than the daily average, orange "
            f"hours more expensive. From April to September, 12:00–15:00 was {gap[2019]:.0f}% cheaper than the average hour in 2019 and "
            f"{gap[2025]:.0f}% cheaper in 2025. Differences beyond ±€80 take the darkest colour.")


def f10_error_clock():
    e = {m: np.abs(both(m) - TRUTH).mean(0) for m in ("lear", "mix")}
    hard, easy = int(e["mix"].argmax()), int(e["mix"].argmin())
    assert 17 <= hard <= 21                                    # the caption below must stay true
    fig = sheet(5.2, 5.6)
    ax = place(fig, 0.75, 0.85, 4.45, 4.55, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    a = np.append(np.arange(24), 0) * 2 * np.pi / 24
    for m in e:
        r = np.append(e[m], e[m][0])
        ax.fill(a, r, color=COLORS[m], alpha=0.13, lw=0)
        ax.plot(a, r, color=COLORS[m], lw=1.5, marker=MARKERS[m], ms=5, mec="white", mew=0.6, label=f"{NAMES[m]} (mean {e[m].mean():.1f})")
    ax.set_ylim(0, 21)
    ax.set_yticks([5, 10, 15, 20], ["", "10", "15", "20"], fontsize=8, color=MUTED)
    ax.set_rlabel_position(67)
    ax.set_xticks(np.arange(0, 24, 3) * 2 * np.pi / 24, range(0, 24, 3))
    ax.spines["polar"].set_color("#bbbbbb")
    ax.set_title("Mean absolute error (€/MWh) by hour, 2024 and 2025", pad=14)
    fig.legend(*ax.get_legend_handles_labels(), loc="center", bbox_to_anchor=(0.5, 0.36 / 5.6), ncol=2, frameon=False)
    save(fig, "10_error_clock")
    return ("The evening is the hardest time to predict.",
            f"Mean absolute error by hour of the day on a 24-hour clock, 2024 and 2025 together; closer to the centre is better. For the average of both AIs, "
            f"the hardest hour is {hard:02d}:00–{hard + 1:02d}:00 (€{e['mix'][hard]:.0f}/MWh) and the easiest is {easy:02d}:00–{easy + 1:02d}:00 "
            f"(€{e['mix'][easy]:.0f}/MWh).")


def f11_lead_over_lear():
    ref = np.abs(both("lear") - TRUTH).mean(1)
    lead = {m: np.cumsum(ref - np.abs(both(m) - TRUTH).mean(1)) for m in ("mix", "tabpfn2", "chronos2")}
    month = pd.Series(np.diff(lead["mix"], prepend=0), DAYS).groupby([DAYS.year, DAYS.month]).sum()
    fig = sheet(6.6, 4.1)
    ax = place(fig, 0.85, 0.65, 6.25, 3.6)
    x = np.arange(len(DAYS))
    for m, v in lead.items():
        ax.plot(x, v, color=COLORS[m], lw=1.6, marker=MARKERS[m], markevery=(30, 61), ms=5.5, mec="white", mew=0.6, label=NAMES[m])
    ax.axhline(0, color=ORANGE, lw=1.6, label="LEAR (reference)")
    ticks = [int(np.argmax(DAYS == d)) for d in pd.to_datetime(["2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01"])]
    ax.set_xticks(ticks, ["Jan 2024", "Jul 2024", "Jan 2025", "Jul 2025"])
    ax.set(xlim=(-8, len(x) + 5), ylabel="Error avoided vs. LEAR (€/MWh, sum)")
    ax.set_title("Lead over LEAR, added up day by day")
    ax.grid(True)
    ax.legend(loc="upper left")
    save(fig, "11_lead_over_lear")
    return (f"The two AIs together beat LEAR in {(month > 0).sum()} of {len(month)} months.",
            "Daily mean absolute error of LEAR minus that of each model, added up from January 2024 to December 2025. A rising line means the model is beating LEAR.")


def f12_opposite_errors():
    ex, ey = ((both(m) - TRUTH).ravel() for m in ("chronos2", "tabpfn2"))
    opp, lim = 100 * np.mean(ex * ey < 0), 30
    out = 100 * np.mean((np.abs(ex) > lim) | (np.abs(ey) > lim))
    fig = sheet(5.0, 5.1)
    ax = place(fig, 0.85, 0.75, 4.65, 4.55)
    gx, gy = np.meshgrid(*[np.linspace(-lim, lim, 160)] * 2)
    z = gaussian_filter(np.histogram2d(ey, ex, bins=160, range=[[-lim, lim]] * 2)[0], 5)
    for c in ((-lim, 0), (0, -lim)):
        ax.add_patch(plt.Rectangle(c, lim, lim, color=GREEN, alpha=0.12, lw=0, zorder=0))
    ax.contourf(gx, gy, z, levels=z.max() * np.array([0.03, 0.07, 0.14, 0.24, 0.38, 0.54, 0.72, 0.88, 1.0]),
                cmap=LinearSegmentedColormap.from_list("p", PURPLES(np.linspace(0.18, 1, 32))), zorder=1)
    ax.axhline(0, color="#444444", lw=0.9, ls="--", zorder=2)
    ax.axvline(0, color="#444444", lw=0.9, ls="--", zorder=2)
    for x, y, ha, va, t in ((-1, 1, "left", "top", "Chronos-2 too low,\nTabPFN-2 too high"), (1, -1, "right", "bottom", "Chronos-2 too high,\nTabPFN-2 too low"),
                            (1, 1, "right", "top", "Both too high"), (-1, -1, "left", "bottom", "Both too low")):
        ax.text(x * (lim - 1.2), y * (lim - 1.2), t, ha=ha, va=va, fontsize=8.5)
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="Chronos-2 error (€/MWh)", ylabel="TabPFN-2 error (€/MWh)")
    signed(ax, "x", [-20, 0, 20])
    signed(ax, "y", [-20, 0, 20])
    ax.set_title("Errors of both AIs in the same hour, 2024 and 2025")
    save(fig, "12_opposite_errors")
    return (f"In {opp:.0f}% of hours, the two AIs miss in opposite directions.",
            f"Joint density of the errors of Chronos-2 and TabPFN-2; darker means more hours. In the green corners one model is too high and the other "
            f"too low, so averaging cancels part of the errors. {out:.0f}% of hours fall outside the range shown.")


def f13_best_mix():
    w = np.linspace(0, 1, 101)
    c = {y: np.array([np.abs(k * P["chronos2", y] + (1 - k) * P["tabpfn2", y] - T[y]).mean() for k in w]) for y in YEARS}
    off = max(v[50] / v.min() - 1 for v in c.values()) * 100
    fig = sheet(6.6, 4.1)
    ax = place(fig, 0.85, 0.75, 6.25, 3.6)
    ax.axvline(50, color="#444444", lw=0.9, ls="--")
    for y, col, mk in ((2024, SKY, "o"), (2025, PURPLE, "D")):
        ax.plot(100 * w, c[y], color=col, lw=1.6, marker=mk, markevery=10, ms=5, mec="white", mew=0.6, label=str(y))
        i = c[y].argmin()
        ax.plot(100 * w[i], c[y][i], "*", color=col, ms=14, mec=INK, mew=0.8, zorder=5)
    ax.plot([], [], "*", color="white", ms=12, mec=INK, mew=0.8, label="Best mix")
    ax.text(51.5, 10.93, "Our choice: 50/50", va="top", fontsize=8.5)
    ax.set(xlim=(-2, 102), ylim=(9.4, 11), xlabel="Weight of Chronos-2 (%), the rest is TabPFN-2", ylabel="Mean absolute error (€/MWh)")
    ax.set_title("Error for every mix of the two AIs")
    ax.grid(True)
    ax.legend(loc="lower right")
    save(fig, "13_best_mix")
    assert all(v[50] < min(v[0], v[-1]) for v in c.values())
    return ("Two AIs are better than one.",
            f"Mean absolute error for every weighting of Chronos-2 and TabPFN-2. Stars mark the best weight in hindsight: {c[2024].argmin()}% Chronos-2 "
            f"in 2024 and {c[2025].argmin()}% in 2025. The simple 50/50 average is within {np.ceil(off * 10) / 10:.1f}% of the best mix in both years. "
            "The vertical axis does not start at zero.")


def f14_uncertainty_fan():
    y = 2025
    fr = [FC[FC.model == "chronos2_zs_covariates"], pd.read_parquet(stage.RESULTS / "second_year/tabpfn2_2025.parquet")]
    q = sum(f.sort_values(["day", "hour"])[config.QCOLS].to_numpy() for f in fr) / 2
    real, point, days = T[y].ravel(), P["mix", y].ravel(), MD.days[POS[y]]
    mondays = [i for i in range(len(days) - 6) if days[i].weekday() == 0]
    err = [np.abs(real[24 * i:24 * i + 168] - point[24 * i:24 * i + 168]).mean() for i in mondays]
    i = mondays[int(np.argsort(err)[len(err) // 2])]
    s, x = slice(24 * i, 24 * i + 168), np.arange(168)
    hit = 100 * np.mean((real >= q[:, 0]) & (real <= q[:, -1]))
    fig = sheet(8.2, 4.1)
    ax = place(fig, 0.85, 0.9, 7.85, 3.6)
    for k, col in enumerate(("#fbdedb", "#f5b7b1", "#ef9187", "#ea6f62")):
        ax.fill_between(x, q[s, k], q[s, -1 - k], color=col, lw=0, label=f"{80 - 20 * k}% interval")
    ax.plot(x, real[s], color=REAL, lw=1.6, label="Real price")
    ax.set(xlim=(-1, 168), ylabel="Price (€/MWh)")
    ax.set_xticks(np.arange(0, 168, 24), [f"{d:%a %-d %b}" for d in days[i:i + 7]])
    for t in ax.get_xticklabels():
        t.set_ha("left")
    ax.set_title("Predicted range of both AIs together, typical week of 2025")
    ax.grid(True)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h[-1:] + h[:-1], l[-1:] + l[:-1], loc="center", bbox_to_anchor=(0.53, 0.36 / 4.1), ncol=5, frameon=False)
    save(fig, "14_uncertainty_fan")
    return ("The AIs also say how sure they are.",
            f"Predicted intervals of the average of both AIs for {days[i]:%-d} to {days[i + 6]:%-d %B %Y}, the week with the median error. "
            f"Over all of 2025, {hit:.0f}% of real prices fell inside the 80% interval.")


def f15_copy_error():
    lags = np.arange(1, 15)
    d = [np.abs(MD.price[stage.BEFORE] - MD.price[stage.BEFORE - k]).mean(1) for k in lags]
    e = np.array([v.mean() for v in d])
    assert e.argmin() == 0 and e[6] < e[2:6].min()
    used = np.isin(lags, baselines.PRICE_LAGS)
    fig = sheet(6.6, 4.1)
    ax = place(fig, 0.85, 0.75, 6.25, 3.6)
    top = max(bars(ax, k, v.mean(), v, PURPLE if u else GREY, fmt="{:.0f}", light=u) for k, v, u in zip(lags, d, used))
    ax.set(ylim=(0, top * 1.2), xlim=(0.4, 14.6), xlabel="Days ago", ylabel="Mean absolute error (€/MWh)")
    ax.set_xticks(lags)
    ax.set_title("Error of copying an old price, 2019 to 2023")
    ax.legend(handles=[Patch(fc=PURPLE, ec=EDGE), Patch(fc=GREY, ec=EDGE)], labels=["Days given to the models", "Other days"], loc="upper left", ncol=2, frameon=False)
    save(fig, "15_copy_error")
    return ("Yesterday is the best clue, then prices one week ago stand out.",
            f"Mean absolute error of copying the price from k days ago, 2019 to 2023; lower is better. Copying yesterday gives {e[0]:.0f} €/MWh and copying "
            f"the same day last week {e[6]:.0f}, better than three to six days ago. Error bars are 95% intervals from resampling whole weeks.")


def f16_taming_spikes():
    x = MD.price[stage.BEFORE].ravel()
    z = baselines.MedianAsinhScaler().fit(x[:, None]).transform(x[:, None])[:, 0]
    lin = (x - np.median(x)) / (1.4826 * np.median(np.abs(x - np.median(x))))
    fig = sheet(9.6, 3.5, [(0.08, 0.08, 4.66, 3.34), (4.86, 0.08, 4.66, 3.34)])
    lim = (min(lin.min(), z.min()) - 0.3, lin.max() + 0.9)
    grid = np.linspace(*lim, 900)
    for k, (v, c, t) in enumerate(((lin, MID, "Before: linear scaling"), (z, PURPLE, "After: asinh scaling"))):
        ax = place(fig, 0.8 + 4.78 * k, 0.75, 4.5 + 4.78 * k, 2.95)
        d = kde(v, grid, 0.12)
        ax.fill_between(grid, d, color=c, alpha=0.25, lw=0)
        ax.plot(grid, d, color=c, lw=1.6)
        ax.annotate(f"€{x.max():.0f}", (v.max(), 0), (v.max(), d.max() * 0.3), ha="center", fontsize=8.5, arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9))
        ax.set(xlim=lim, ylim=(0, d.max() * 1.08), xlabel="Distance from the median, in typical steps", ylabel="Density")
        ax.set_title(t)
        ax.grid(True)
    save(fig, "16_taming_spikes")
    return ("Spikes are pulled closer, not deleted.",
            f"Hourly prices from 2019 to 2023 after linear scaling (a) and after the asinh scaling used for the trained models (b). The highest price, "
            f"€{x.max():.0f}/MWh, moves from {lin.max():.0f} typical steps above the median to {z.max():.1f}. The order of the prices does not change.")


KIND = {"Price": REAL, "Demand forecast": GREEN, "Wind + solar forecast": SKY}


def f17_input_map():
    x = baselines.lear_features(MD, MD.positions("2025-06-02", "2025-06-02"))[0][0].reshape(10, 24)
    fig = sheet(7.0, 6.1)
    ax = place(fig, 2.75, 0.75, 6.7, 5.65)
    y = 0.0
    for n, i in enumerate([3, 2, 1, 0, 6, 5, 4, 9, 8, 7]):
        kind, lag = stage.BLOCKS[i]
        y -= 0.5 * (n in (4, 7))
        same = [j for j, b in enumerate(stage.BLOCKS) if b[0] == kind]
        lo, hi = min(0, x[same].min()), x[same].max()
        ax.bar(np.arange(24), (x[i] - lo) / (hi - lo) * 0.82, bottom=y, width=0.84, color=KIND[kind], alpha=1 if lag == 0 else 0.7, ec=EDGE, lw=0.4)
        ax.text(-1, y + 0.3, stage.WHEN[lag].capitalize(), ha="right", va="center", fontweight="bold" if lag == 0 else "normal")
        if n in (0, 4, 7):
            ax.text(-14.6, y + 0.3, kind.replace(" forecast", "\nforecast"), fontsize=9.5, fontweight="bold", va="center")
        y -= 1
    ax.set(xlim=(-0.6, 23.6), ylim=(y + 0.8, 1.0), yticks=[], xlabel="Hour of the day")
    ax.spines["left"].set_visible(False)
    ax.set_xticks(range(0, 24, 4))
    ax.set_title("Inputs for Monday 2 June 2025")
    save(fig, "17_input_map")
    return ("What a model sees before predicting one day: 240 numbers.",
            "The inputs of LEAR and the DNN for one example day: ten blocks of 24 hourly values. Prices are known only for past days; the demand, wind and "
            "solar forecasts are also known for the day itself (full colour). Each kind of data has its own scale.")


def f18_lear_inputs():
    t = MD.pos("2024-01-01")
    pos = np.arange(t - 1456, t)
    x, dummies = baselines.lear_features(MD, pos)
    x = baselines.MedianAsinhScaler().fit(x).transform(x)
    y = baselines.MedianAsinhScaler().fit(MD.price[pos]).transform(MD.price[pos])
    full, spread, share, kept = np.hstack([x, dummies]), x.std(0), np.zeros(10), []
    for h in range(24):
        alpha = max(LassoLarsIC(criterion="aic", max_iter=2500).fit(full, y[:, h]).alpha_, 1e-6)
        c = Lasso(alpha=alpha, max_iter=2500).fit(full, y[:, h]).coef_[:240]
        w = np.abs(c) * spread
        share += w.reshape(10, 24).sum(1) / w.sum() / 24 * 100
        kept.append(np.count_nonzero(c))
    assert share.argmax() == 0
    fig = sheet(6.6, 4.4)
    ax = place(fig, 2.45, 0.75, 6.2, 3.9)
    order = np.argsort(share)
    for i, k in enumerate(order):
        ax.barh(i, share[k], 0.78, color=KIND[stage.BLOCKS[k][0]], ec=EDGE, lw=0.8)
        ax.text(share[k] + 0.3, i, f"{share[k]:.0f}%", va="center", fontsize=8.5, fontweight="bold")
    ax.set_yticks(range(10), [f"{stage.BLOCKS[k][0].replace(' forecast', '')}, {stage.WHEN[stage.BLOCKS[k][1]]}" for k in order])
    ax.set(xlim=(0, share.max() * 1.12), xlabel="Share of total weight (%)")
    ax.set_title("What LEAR relies on")
    ax.grid(True, axis="x")
    ax.legend(handles=[Patch(fc=c, ec=EDGE) for c in KIND.values()], labels=list(KIND), loc="lower right")
    save(fig, "18_lear_inputs")
    return ("LEAR leans most on yesterday's prices.",
            f"Share of LEAR's total weight for each block of 24 inputs (absolute coefficient times the spread of the input, averaged over the 24 hourly "
            f"models), trained on 2020 to 2023. Yesterday's prices carry {share[0]:.0f}%. LEAR keeps about {np.mean(kept):.0f} of the 240 inputs for each hour and drops the rest.")


def f19_fair_split():
    fig = sheet(8.2, 4.7, [(0.08, 2.78, 8.04, 1.84), (0.08, 0.08, 8.04, 2.58)])

    def block(ax, a, b, y, h, color, edge, text, ink=INK, bold=True):
        ax.add_patch(FancyBboxPatch((a + 0.03, y), b - a - 0.06, h, boxstyle="round,pad=0,rounding_size=0.06", fc=color, ec=edge, lw=1.2))
        ax.text((a + b) / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5, color=ink, fontweight="bold" if bold else "normal")

    ax = place(fig, 0.4, 2.85, 7.85, 4.25)
    for a, b, c, e, t, s, ink in ((2018.75, 2023, "#f2f2f2", MID, "History", "Models learn", INK), (2023, 2024, "#eee7f4", LILAC, "2023", "Choose the DNN", INK),
                                  (2024, 2026, PURPLE, PURPLE, "2024 and 2025", "Compare models, test ideas", "white"), (2026, 2027, REAL, REAL, "2026", "Sealed test", "white")):
        block(ax, a, b, 0.55, 0.5, c, e, t, ink)
        ax.text((a + b) / 2, 0.4, s, ha="center", va="top", fontsize=8.5, color=MUTED)
    ax.set(xlim=(2018.7, 2027.05), ylim=(0, 1.4))
    ax.set_title("The job of each year", y=0.88)
    ax.axis("off")
    ax = place(fig, 0.4, 0.2, 7.85, 2.4)
    for i, (s, t) in enumerate(((2024.0, "First week to predict"), (2024.55, "A later week"), (2025.1, "Even later"))):
        y = 1.3 - 0.58 * i
        block(ax, s - 3.99, s, y, 0.42, "#eee7f4", LILAC, "Past prices the model may use", bold=False)
        ax.add_patch(plt.Rectangle((s + 0.02, y), 0.12, 0.42, fc=ORANGE, lw=0))
        ax.text(s + 0.22, y + 0.21, t, va="center")
    ax.set(xlim=(2018.7, 2027.05), ylim=(0, 2.2))
    ax.set_title("The window moves forward inside each test year", y=0.88)
    ax.axis("off")
    save(fig, "19_fair_split")
    return ("How we avoid fooling ourselves.",
            "(a) Each year has one job; 2026 stays sealed and is scored once. (b) A model never sees prices from the days it must predict. The example "
            "uses a window of four years of history that moves forward with each prediction (orange).")


def f20_ranking():
    daily = {y: pd.DataFrame({m: np.abs(P[m, y] - T[y]).mean(1) for m in NAMES}) for y in YEARS}
    fig = sheet(8.6, 4.2)
    for k, y in enumerate(YEARS):
        ax = place(fig, 0.6 + 3.9 * k, 1.05, 3.9 + 3.9 * k, 3.65)
        order = daily[y].mean().sort_values(ascending=False).index
        top = [bars(ax, i, daily[y][m].mean(), daily[y][m], PURPLE if m == "mix" else GREY, fmt="{:.2f}", light=m == "mix") for i, m in enumerate(order)]
        assert order[-1] == "mix"
        if not base.beats(daily[y], "mix", order[-2]):
            h = max(top[-2:]) + 1.6
            ax.plot([4, 4, 5, 5], [h - 0.6, h, h, h - 0.6], color=MUTED, lw=1)
            ax.text(4.5, h + 0.2, "n.s.", ha="center", va="bottom", style="italic", color="#444444")
        ax.set(xlim=(-0.6, 5.6), ylim=(0, 34))
        slanted(ax, [NAMES[m] for m in order])
        right_axis(ax, "Mean absolute error (€/MWh)" if k else None)
        ax.set_title(str(y), fontweight="bold")
    save(fig, "20_ranking")
    gain = [100 * (1 - daily[y]["mix"].mean() / daily[y]["lear"].mean()) for y in YEARS]
    return (f"The two AIs together miss {gain[0]:.0f}% (2024) and {gain[1]:.0f}% (2025) less than LEAR.",
            "Mean absolute error of every model; lower is better. “Both AIs” is the average of Chronos-2 and TabPFN-2. Error bars are 95% intervals from "
            "resampling whole weeks. n.s.: no significant difference between the two best models (one-sided Diebold–Mariano test at 5% and 95% interval of the gain above zero).")


def f21_finetune_curves():
    log = json.loads((stage.RESULTS / "tables/finetune_log.json").read_text())
    fig = sheet(6.6, 4.1)
    ax = place(fig, 0.85, 0.75, 6.25, 3.6)
    best = {}
    for m, c, mk in ((3, ORANGE, "o"), (12, BLUE, "s"), (48, PURPLE, "D")):
        v = np.array(log[f"chronos2_ft_{m}m"]["val_history"])
        i = v[:, 1].argmin()
        best[m] = int(v[i, 0])
        ax.plot(v[:, 0], v[:, 1], color=c, lw=1.6, marker=mk, ms=5, mec="white", mew=0.6, label=f"{m} months")
        ax.plot(v[i, 0], v[i, 1], "*", color=c, ms=14, mec=INK, mew=0.8, zorder=5)
    ax.plot([], [], "*", color="white", ms=12, mec=INK, mew=0.8, label="Best step")
    ax.set(xlim=(0, 2050), xlabel="Training steps", ylabel="Validation loss on 2024")
    ax.set_title("Fine-tuning Chronos-2 on German prices")
    ax.grid(True)
    ax.legend(loc="center right", bbox_to_anchor=(1, 0.52))
    save(fig, "21_finetune_curves")
    return ("With too little data, fine-tuning makes the model worse again.",
            f"Validation loss on 2024 while fine-tuning Chronos-2 on 3, 12 or 48 months of prices; lower is better. Stars mark the best step: {best[3]}, "
            f"{best[12]} and {best[48]}. The vertical axis does not start at zero.")


def f22_ideas():
    checks = stage.RESULTS / "checks"
    check = lambda f: {y: points(checks / f"{f}_{y}.parquet") for y in YEARS}
    rows = [("Average with TabPFN-2", {y: P["mix", y] for y in YEARS}),
            ("Average with LEAR", {y: (P["chronos2", y] + P["lear", y]) / 2 for y in YEARS}),
            ("Average with the DNN", {y: (P["chronos2", y] + P["dnn", y]) / 2 for y in YEARS})]
    rows += [(f"Fine-tune on {m} months", {2025: CH25[f"chronos2_ft_{m}m"]}) for m in (12, 48, 3)]
    rows += [(f"History of {d} days, not 85", check(f"chronos2_history_{d}d")) for d in (170, 340, 28)]
    rows += [("Add gas, coal, CO₂ prices", check("chronos_with_fuel_prices"))]
    fig = sheet(7.0, 5.1)
    ax = place(fig, 2.45, 0.75, 6.65, 4.6)
    ax.axvline(0, color="#444444", lw=0.9, ls="--")
    better, worse = [], []
    for i, (name, preds) in enumerate(reversed(rows)):
        res = {}
        for y, p in preds.items():
            a, b = np.abs(p - T[y]).mean(1), np.abs(P["chronos2", y] - T[y]).mean(1)
            d = week_draws(len(a))
            res[y] = 100 * (a.mean() / b.mean() - 1), *interval(100 * (a[d].mean(1) / b[d].mean(1) - 1))
        good, bad = all(r[2] < 0 for r in res.values()), all(r[1] > 0 for r in res.values())
        better += [name] * good
        worse += [name] * bad
        c = PURPLE if good else ORANGE if bad else MID
        for y, (v, lo, hi) in res.items():
            h = i + (0.17 if y == 2024 else -0.17) * (len(res) == 2)
            ax.plot([lo, hi], [h, h], color=c, lw=1.4)
            ax.plot(v, h, "o", ms=6.5, mfc="white" if y == 2024 else c, mec=c, mew=1.5)
    ax.set_yticks(range(len(rows)), [n for n, _ in reversed(rows)])
    ax.set(ylim=(-0.6, len(rows) - 0.4), xlabel="Change in error compared with Chronos-2 as it is (%)")
    signed(ax, "x", [-10, -5, 0, 5, 10])
    ax.set_title("Ten ideas to improve Chronos-2")
    ax.grid(True, axis="x")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=6.5, mfc=f, mec=MUTED, mew=1.5) for f in ("white", MUTED)], labels=["2024", "2025"], loc="lower left")
    save(fig, "22_ideas")
    assert better == ["Average with TabPFN-2"]
    return ("We tried ten ideas and one clearly helped.",
            f"Change in mean absolute error compared with zero-shot Chronos-2; left is better. Lines are 95% intervals from resampling whole weeks. Purple: the interval is "
            f"below zero in every year tested. Orange: above zero in every year tested ({', '.join(n[0].lower() + n[1:] for n in reversed(worse))}). Grey: no clear change. Fine-tuning was tested on 2025 only.")


def f23_information_first():
    preds = {"Past prices only": (CH25["chronos2_zs_univariate"], GREY), "+ demand, wind, solar": (P["chronos2", 2025], PURPLE), "LEAR (same forecasts)": (P["lear", 2025], ORANGE)}
    real, res = T[2025], MD.covariates["res_fc"]
    windy = res[POS[2025]] > np.quantile(res[POS[2024]], 0.8)
    groups = {"All hours": np.ones_like(windy), "Very windy\nor sunny hours": windy, "Other hours": ~windy, "Prices\nbelow zero": real < 0}
    draws, val = week_draws(len(real)), {}
    fig = sheet(7.0, 4.3)
    ax = place(fig, 0.85, 0.85, 6.65, 3.8)
    for g, (gn, mask) in enumerate(groups.items()):
        for k, (n, (p, c)) in enumerate(preds.items()):
            e = np.abs(p - real) * mask
            v = val[gn, n] = e.sum() / mask.sum()
            lo, hi = interval(e.sum(1)[draws].sum(1) / mask.sum(1)[draws].sum(1))          # hours per week differ, so resample sums
            x = g + 0.27 * (k - 1)
            ax.bar(x, v, 0.26, color=c, ec=EDGE, lw=0.8, label=n if g == 0 else None)
            ax.errorbar(x, v, [[v - lo], [hi - v]], color="#333333", lw=1, capsize=2.5)
            ax.text(x, 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color=INK if k == 0 else "white")
    ax.set_xticks(range(4), list(groups))
    ax.set(xlim=(-0.5, 3.5), ylim=(0, 34), ylabel="Mean absolute error (€/MWh)")
    ax.set_title("Zero-shot Chronos-2 with and without the forecasts, 2025")
    ax.grid(True, axis="y")
    ax.legend(loc="upper center", ncol=3)
    save(fig, "23_information_first")
    cut = {g: 100 * (1 - val[g, "+ demand, wind, solar"] / val[g, "Past prices only"]) for g in groups}
    assert max(cut, key=cut.get) == list(groups)[1]
    return (f"Weather and demand forecasts cut the error by {cut['All hours']:.0f}%.",
            f"Mean absolute error in 2025 by type of hour; lower is better. The gain is largest in very windy or sunny hours ({cut[list(groups)[1]]:.0f}%), defined in advance as a "
            f"wind + solar forecast above the top-20% limit of 2024. Error bars are 95% intervals from resampling whole weeks.")


def f24_error_shapes():
    err = {m: (both(m) - TRUTH).ravel() for m in NAMES}
    grid = np.linspace(-60, 60, 600)
    dens = {m: kde(e, grid, 2.0) for m, e in err.items()}
    unit = max(d.max() for d in dens.values()) / 1.45
    near = {m: 100 * (np.abs(e) <= 10).mean() for m, e in err.items()}
    fig = sheet(6.6, 5.6)
    ax = place(fig, 1.05, 0.75, 5.0, 4.95)
    for i, m in enumerate(NAMES):
        b, d = 5 - i, dens[m] / unit
        ax.fill_between(grid, b, b + d, color="white", lw=0, zorder=2 * i + 2)
        ax.fill_between(grid, b, b + d, color=COLORS[m], alpha=0.3, lw=0, zorder=2 * i + 2)
        ax.plot(grid, b + d, color=COLORS[m], lw=1.5, zorder=2 * i + 3)
        bold = "bold" if m == "mix" else "normal"
        ax.text(70, b + 0.08, f"{near[m]:.0f}%", ha="center", fontweight=bold)
        ax.text(87, b + 0.08, f"{err[m].mean():+.1f}".replace("-", "−").replace("+0.0", "0.0"), ha="center", fontweight=bold)
    ax.text(70, 5.95, "Within\n€10", ha="center", fontsize=8.5, color=MUTED)
    ax.text(87, 5.95, "Mean\nerror (€)", ha="center", fontsize=8.5, color=MUTED)
    ax.axvline(0, color="#444444", lw=0.9, ls="--", zorder=60)
    ax.set(xlim=(-60, 60), ylim=(0, 6.45), xlabel="Forecast minus real price (€/MWh)")
    ax.set_yticks(range(6), [NAMES[m] for m in reversed(NAMES)])
    ax.get_yticklabels()[0].set_fontweight("bold")
    signed(ax, "x", [-60, -40, -20, 0, 20, 40, 60])
    ax.set_title("Hourly forecast errors, 2024 and 2025")
    ax.grid(True, axis="x")
    save(fig, "24_error_shapes")
    assert max(near, key=near.get) == "mix"
    return (f"The two AIs together land within €10 of the real price {near['mix']:.0f}% of the time.",
            "Kernel density of forecast minus real price for every hour of 2024 and 2025, all on the same scale; taller and narrower is better. The columns give the "
            "share of hours within €10/MWh and the mean error (negative means too low on average). Errors beyond ±€60 are not shown.")


FIGURES = {int(n[1:].split("_")[0]): f for n, f in list(globals().items()) if n[0] == "f" and n[1:].split("_")[0].isdigit()}


def run(n):
    return n, *FIGURES[n]()


def main():
    chosen = [int(a) for a in sys.argv[1:]] or sorted(FIGURES)
    text = ["# Story figures in the style of the Chronos-2 paper\n",
            "Written by `scripts/21_paper_style_story.py`. Do not edit by hand: the numbers are computed from the data.\n"]
    if len(chosen) > 4:
        with ProcessPoolExecutor(4) as pool:
            done = list(pool.map(run, chosen))
    else:
        done = [run(n) for n in chosen]
    for n, head, rest in done:
        text += [f"![Figure {n}]({FIGURES[n].__name__[1:]}.png)\n", f"**Figure {n}: {head}** {rest} {SOURCE}\n"]
        print(f"{n}: {head} {rest}\n")
    if len(chosen) == len(FIGURES):
        (OUT / "captions.md").write_text("\n".join(text))


if __name__ == "__main__":
    main()
