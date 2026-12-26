"""More shareable charts, on 2018-2025 only (2026 is the sealed test). Same style as 07_story_plots.py.

    PYTHONPATH=src python scripts/14_more_plots.py        # writes results/DE_RECENT/figures/story/9_*.png to 14_*.png

Every number in a title is computed from the data.
"""
import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from epf import config, data, forecasts

spec = importlib.util.spec_from_file_location("story", Path(__file__).with_name("07_story_plots.py"))
story = importlib.util.module_from_spec(spec)
spec.loader.exec_module(story)
canvas, save, INK, MUTED, FAINT = story.canvas, story.save, story.INK, story.MUTED, story.FAINT
BLUE, ORANGE, AQUA, BLUES = story.BLUE, story.ORANGE, "#00b894", story.BLUES      # Chronos-2, LEAR, TabPFN-2
NAMES = {"lear": "LEAR", "chronos2": "Chronos-2", "tabpfn2": "TabPFN-2", "mix": "Both AIs together"}
COLORS = {"lear": ORANGE, "chronos2": BLUE, "tabpfn2": AQUA, "mix": INK}

config.use_market("DE_RECENT")
MD = data.load_market()
assert MD.days[-1] < pd.Timestamp("2026-01-01"), "2026 is the sealed test year"
D = config.FORECAST_DIR.parent / "second_year"
POS = {y: MD.positions(f"{y}-01-01", f"{y}-12-31") for y in (2024, 2025)}


def load(name, year):
    old = {"chronos2": "chronos2_zs_covariates"}
    file = {"lear": "lear_4windows", "tabpfn2": "tabpfn2", "chronos2": "chronos2_zs_covariates"}[name]
    path = D / f"{file}_{year}.parquet"
    f = pd.read_parquet(path) if path.exists() else forecasts.load_all().query("model == @old[@name]")
    f = f.sort_values(["day", "hour"])
    assert len(f) == 24 * len(POS[year])
    return f


FRAMES = {(m, y): load(m, y) for m in ("lear", "chronos2", "tabpfn2") for y in POS}
P = {k: f.point.to_numpy().reshape(-1, 24) for k, f in FRAMES.items()}
for y in POS:
    P["mix", y] = (P["chronos2", y] + P["tabpfn2", y]) / 2
T = {y: MD.price[p] for y, p in POS.items()}
both = lambda m: np.vstack([P[m, y] for y in POS])
TRUTH, DAYS = np.vstack(list(T.values())), MD.days[np.concatenate(list(POS.values()))]


def price_carpet():
    """Every hour of seven years: cheaper or dearer than that day's average."""
    keep = MD.days >= "2019-01-01"
    rel = MD.price - MD.price.mean(1, keepdims=True)
    days = MD.days[keep]
    smooth = pd.DataFrame(rel, index=MD.days).rolling(15, center=True, min_periods=5).mean()[keep].to_numpy()
    noon = {y: MD.price[(MD.days.year == y) & MD.days.month.isin([4, 5, 6, 7, 8, 9])] for y in (2019, 2025)}
    gap = {y: 100 * (1 - v[:, 12:15].mean() / v.mean()) for y, v in noon.items()}     # in %, so the price level does not matter
    fig, ax = canvas("The sun is carving a hole in the middle of the day",
                     f"From April to September, 12:00–15:00 was {gap[2019]:.0f}% cheaper than the average hour in 2019, and {gap[2025]:.0f}% in 2025.",
                     height=5.8, note="Colours show a 15-day average.")
    fig.subplots_adjust(right=0.87)
    cmap = LinearSegmentedColormap.from_list("div", ["#0e3d7e", "#257de0", "#9dc8f7", "#efefef", "#f6b0ae", "#ec4647", "#8f1f20"])
    im = ax.imshow(smooth.T, aspect="auto", origin="lower", cmap=cmap, vmin=-80, vmax=80, interpolation="bilinear",
                   extent=[0, len(days), 0, 24])
    starts = [int(np.argmax(days.year == y)) for y in range(2019, 2026)]
    for s in starts[1:]:
        ax.axvline(s, color="white", lw=1.2)
    ax.set_xticks([s + 182 for s in starts], range(2019, 2026), fontsize=12)
    ax.set_yticks([0, 6, 12, 18, 24], ["00:00", "06:00", "12:00", "18:00", "24:00"])
    ax.spines["bottom"].set_visible(False)
    cax = fig.add_axes([0.89, 0.30, 0.014, 0.36])
    cb = fig.colorbar(im, cax=cax, ticks=[-80, 0, 80])
    cb.outline.set_visible(False)
    cb.ax.set_yticklabels(["−€80\nor more", "Daily\naverage", "+€80\nor more"], fontsize=10)
    save(fig, "9_price_carpet")


def error_clock():
    """Average error by hour of the day, on a 24-hour clock."""
    e = {m: np.abs(both(m) - TRUTH).mean(0) for m in ("lear", "mix")}
    worst = int(e["mix"].argmax())
    best = int(e["mix"].argmin())
    fig = plt.figure(figsize=(9, 8.4))
    H = 8.4
    fig.text(0.05, 1 - 0.42 / H, "When is the price hardest to predict?", fontsize=18, fontweight="bold", va="center")
    fig.text(0.05, 1 - 0.80 / H, "Average error by hour of the day, 2024 and 2025. Closer to the centre is better.", fontsize=12,
             color=MUTED, va="center")
    fig.text(0.05, 0.22 / H, "Data: Bundesnetzagentur | SMARD.de (CC BY 4.0). German day-ahead electricity market.", fontsize=9,
             color=MUTED, va="center")
    ax = fig.add_axes([0.14, 0.09, 0.72, 0.72], projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    a = np.append(np.arange(24), 0) * 2 * np.pi / 24
    for m, al in (("lear", 0.16), ("mix", 0.10)):
        r = np.append(e[m], e[m][0])
        ax.fill(a, r, color=COLORS[m], alpha=al, lw=0)
        ax.plot(a, r, color=COLORS[m], lw=2.4, solid_joinstyle="round")
    top = np.ceil(max(v.max() for v in e.values()) / 5) * 5
    ax.set_ylim(0, top * 1.04)
    ax.grid(False)
    ax.spines["polar"].set_visible(False)
    for r in (10, 20):
        ax.plot(np.linspace(0, 2 * np.pi, 200), [r] * 200, color=FAINT, lw=1, zorder=0)
        ax.text(4.5 * 2 * np.pi / 24, r, f"€{r}", color=MUTED, fontsize=10, ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=1))
    ax.set_yticks([])
    ax.set_xticks(np.arange(0, 24, 3) * 2 * np.pi / 24, [f"{h:02d}:00" for h in range(0, 24, 3)], fontsize=12)
    ax.tick_params(pad=6)
    ax.plot(worst * 2 * np.pi / 24, e["mix"][worst], "o", color=INK, ms=8, mec="white", mew=2)
    fig.text(0.05, 0.835, "●", color=ORANGE, fontsize=13, va="center")
    fig.text(0.075, 0.835, f"LEAR (classic model): €{e['lear'].mean():.1f} on average", fontsize=12, va="center")
    fig.text(0.05, 0.803, "●", color=INK, fontsize=13, va="center")
    fig.text(0.075, 0.803, f"Both AIs together: €{e['mix'].mean():.1f} on average", fontsize=12, va="center")
    fig.text(0.95, 0.835, f"Hardest hour: {worst:02d}:00–{worst + 1:02d}:00 (€{e['mix'][worst]:.0f})", fontsize=12, ha="right", va="center")
    fig.text(0.95, 0.803, f"Easiest hour: {best:02d}:00–{best + 1:02d}:00 (€{e['mix'][best]:.0f})", fontsize=12, ha="right", va="center",
             color=MUTED)
    save(fig, "10_error_clock")


def lead_race():
    """Error avoided against LEAR, added up day after day."""
    base = np.abs(both("lear") - TRUTH).mean(1)
    lead = {m: np.cumsum(base - np.abs(both(m) - TRUTH).mean(1)) for m in ("chronos2", "tabpfn2", "mix")}
    month = pd.Series(np.diff(lead["mix"], prepend=0), DAYS).groupby([DAYS.year, DAYS.month]).sum()
    fig, ax = canvas(f"Together, the AIs beat the classic model in {(month > 0).sum()} of {len(month)} months",
                     "Error avoided compared with LEAR, added up day by day (€/MWh). Rising means beating LEAR.",
                     note="Months won: both AIs together.")
    fig.subplots_adjust(right=0.77)
    x = np.arange(len(DAYS))
    ax.axhline(0, color=ORANGE, lw=2)
    for m in ("chronos2", "tabpfn2", "mix"):
        ax.plot(x, lead[m], color=COLORS[m], lw=2.8 if m == "mix" else 2)
        ax.text(len(x) + 8, lead[m][-1], NAMES[m], fontsize=12, va="center", fontweight="bold" if m == "mix" else "normal")
    ax.text(len(x) + 8, 0, "LEAR", fontsize=12, va="center")
    ticks = [int(np.argmax(DAYS == d)) for d in pd.to_datetime(["2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01"])]
    ax.set_xticks(ticks, ["Jan 2024", "Jul 2024", "Jan 2025", "Jul 2025"])
    for t in ax.get_xticklabels():
        t.set_ha("left")
    ax.set(xlim=(0, len(x)), yticks=[0, 500, 1000, 1500])
    save(fig, "11_lead_over_lear")
    return {m: v[-1] for m, v in lead.items()}


def opposite_errors():
    """Joint density of the errors of the two AIs."""
    from scipy.ndimage import gaussian_filter
    ex, ey = (both(m) - TRUTH for m in ("chronos2", "tabpfn2"))
    ex, ey = ex.ravel(), ey.ravel()
    opp = np.mean(ex * ey < 0) * 100
    lim = 30
    fig, ax = canvas(f"In {opp:.0f}% of hours, the two AIs miss in opposite directions",
                     "Errors of both models for the same hour, 2024 and 2025. In the green corners, averaging cancels part of them.",
                     height=7.6, note=f"{np.mean((abs(ex) > lim) | (abs(ey) > lim)) * 100:.0f}% of hours fall outside the range shown.")
    g = np.linspace(-lim, lim, 160)
    gx, gy = np.meshgrid(g, g)
    z = gaussian_filter(np.histogram2d(ey, ex, bins=160, range=[[-lim, lim]] * 2)[0], 5)
    levels = z.max() * np.array([0.03, 0.07, 0.14, 0.24, 0.38, 0.54, 0.72, 0.88, 1.0])
    for x0, y0 in ((-lim, 0), (0, -lim)):
        ax.add_patch(plt.Rectangle((x0, y0), lim, lim, color=AQUA, alpha=0.13, lw=0, zorder=0))
    ax.contourf(gx, gy, z, levels=levels, cmap=LinearSegmentedColormap.from_list("b", BLUES(np.linspace(0.18, 1, 32))), zorder=1)
    ax.axhline(0, color=MUTED, lw=1, zorder=2)
    ax.axvline(0, color=MUTED, lw=1, zorder=2)
    ax.text(-lim + 1.5, lim - 1.5, "Chronos-2 too low,\nTabPFN-2 too high", va="top", fontsize=12)
    ax.text(lim - 1.5, -lim + 1.5, "Chronos-2 too high,\nTabPFN-2 too low", ha="right", fontsize=12)
    ax.text(lim - 1.5, lim - 1.5, "Both too high", ha="right", va="top", fontsize=12, color=MUTED)
    ax.text(-lim + 1.5, -lim + 1.5, "Both too low", fontsize=12, color=MUTED)
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="Chronos-2 error (€/MWh)", ylabel="TabPFN-2 error (€/MWh)")
    t = [-20, 0, 20]
    ax.set_xticks(t, ["−20", "0", "+20"])
    ax.set_yticks(t, ["−20", "0", "+20"])
    ax.set_aspect("equal")
    save(fig, "12_opposite_errors")


def mix_curve():
    """Error for every possible weighting of the two AIs."""
    w = np.linspace(0, 1, 101)
    c = {y: np.array([np.abs(k * P["chronos2", y] + (1 - k) * P["tabpfn2", y] - T[y]).mean() for k in w]) for y in POS}
    off = max(v[50] / v.min() - 1 for v in c.values()) * 100
    fig, ax = canvas("Two AIs are better than one",
                     f"Average error for every possible mix (€/MWh). A simple 50/50 is within {np.ceil(off * 10) / 10:.1f}% of the best mix in both years.",
                     note="The vertical axis does not start at zero.")
    for y, col in ((2024, "#84b9f3"), (2025, BLUE)):
        ax.plot(w, c[y], color=col, lw=2.8)
        i = c[y].argmin()
        ax.plot(w[i], c[y][i], "o", color=col, ms=9, mec="white", mew=2, zorder=5)
        ax.plot(0.5, c[y][50], "D", color=INK, ms=8, mec="white", mew=1.6, zorder=6)
        ax.text(0.03, c[y][3] + 0.06, str(y), fontsize=13, fontweight="bold")
        ax.text(w[i], c[y][i] - 0.05, f"Best in {y}: {w[i] * 100:.0f}% Chronos-2", ha="center", va="top", fontsize=11, color=MUTED,
                bbox=dict(fc="white", ec="none", pad=1.5))
    ax.plot([0.5, 0.5], [9.3, 10.75], color=MUTED, lw=1, ls=(0, (5, 4)), zorder=0)
    ax.text(0.5, 10.80, "Our choice: 50/50", ha="center", fontsize=12, fontweight="bold")
    ax.set(xlim=(0, 1), ylim=(9.3, 11), yticks=[9.5, 10, 10.5, 11])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["TabPFN-2\nonly", "25% Chronos-2", "50%", "75% Chronos-2", "Chronos-2\nonly"])
    save(fig, "13_best_mix")


def uncertainty_fan():
    """The predicted range against the real price, for the week with the median error."""
    y = 2025
    q = sum(FRAMES[m, y][config.QCOLS].to_numpy() for m in ("chronos2", "tabpfn2")) / 2
    real, point = T[y].ravel(), P["mix", y].ravel()
    mondays = [i for i in range(len(POS[y]) - 6) if MD.days[POS[y][i]].dayofweek == 0]
    err = [np.abs(real[24 * i:24 * i + 168] - point[24 * i:24 * i + 168]).mean() for i in mondays]
    i = mondays[int(np.argsort(err)[len(err) // 2])]
    s = slice(24 * i, 24 * i + 168)
    hit = np.mean((real >= q[:, 0]) & (real <= q[:, -1])) * 100
    a, b = MD.days[POS[y][i]], MD.days[POS[y][i + 6]]
    fig, ax = canvas("The AIs also say how sure they are",
                     f"A typical week: {a.day} {a:%B} to {b.day} {b:%B} {y}. In {y}, {hit:.0f}% of prices fell in the 80% range.",
                     note="The week with the median error.")
    x = np.arange(168)
    shades = ["#d8e8fb", "#b6d5f8", "#8fbff5", "#62a6f0"]
    for k, col in enumerate(shades):
        ax.fill_between(x, q[s, k], q[s, -1 - k], color=col, lw=0)
    ax.plot(x, real[s], color=INK, lw=2)
    ax.axhline(0, color=MUTED, lw=1, ls=(0, (5, 4)), zorder=0)
    lo, hi = min(q[s].min(), real[s].min()), max(q[s].max(), real[s].max())
    ax.set(xlim=(0, 167), ylim=(lo - 0.05 * (hi - lo), hi + 0.24 * (hi - lo)), ylabel="Price (€/MWh)")
    ax.set_xticks(np.arange(12, 168, 24), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    t = ax.transAxes
    ax.plot([0.01, 0.045], [0.955] * 2, color=INK, lw=2.4, transform=t)
    ax.text(0.055, 0.955, "Real price", va="center", fontsize=11.5, transform=t)
    for k, col in enumerate(shades):
        ax.add_patch(plt.Rectangle((0.19 + 0.022 * k, 0.935), 0.022, 0.04, color=col, lw=0, transform=t))
    ax.text(0.29, 0.955, "Predicted range, from 80% (light) to 20% (dark)", va="center", fontsize=11.5, transform=t)
    save(fig, "14_uncertainty_fan")


if __name__ == "__main__":
    price_carpet()
    error_clock()
    print({k: round(float(v)) for k, v in lead_race().items()})
    opposite_errors()
    mix_curve()
    uncertainty_fan()
