"""Figures 1-6: the market and its extremes. Observed data only."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import gaussian_kde

from extreme import events
from extreme.setup import event, market
from extreme.style import GRID, HIGH, INK, MUTED, NEG, save

md = market()
P, days, year = md.price, md.days, md.days.year.to_numpy()
resid = (md.covariates["load_fc"] - md.covariates["res_fc"]) / 1000
yh, u, _ = event("high")
yn = event("neg")[0]
EV = {"high": (np.nan_to_num(yh), HIGH, "High (above the past 90-day 99% quantile)"), "neg": (yn, NEG, "Negative")}

# 1 ---- history
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.fill_between(days, P.min(1), P.max(1), color="#c9ced6", lw=0, label="Range of the 24 hourly prices")
ax.plot(days, pd.Series(P.mean(1)).rolling(7, center=True).mean(), color=INK, lw=0.9, label="Mean price, 7-day average")
ax.plot(days, u, color=HIGH, lw=1.1, label="Threshold for a high price")
ax.axhline(0, color="#555555", lw=0.6)
ax.set(ylabel="Price (€/MWh)", title="German day-ahead prices and the moving threshold for 'high'", xlim=(days[0], days[-1]))
ax.legend(loc="upper left", ncols=1)
save(fig, "01_price_history")

# 2 ---- distribution and tails
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.5))
shades = {2023: "#b9c3cf", 2024: "#8d9db0", 2025: "#5c7089", 2026: INK}
g = np.linspace(-120, 420, 600)
for y, c in shades.items():
    p = P[year == y].ravel()
    axs[0].plot(g, gaussian_kde(p, 0.08)(g), color=c, label=str(y))
    for ax, v in ((axs[1], p[p > 0]), (axs[2], -p[p < 0])):
        s = np.sort(v)[::-1]
        ax.plot(s, np.arange(1, len(s) + 1) / len(p), color=c, lw=1.3, label=str(y))
axs[0].set(title="Distribution", xlabel="Price (€/MWh)", ylabel="Density (kernel estimate)", xlim=(-120, 420))
axs[1].set(title="Upper tail", xlabel="Price x (€/MWh)", ylabel="Share of hours with a price above x", xscale="log", yscale="log", xlim=(80, 1100), ylim=(1e-4, 1))
axs[2].set(title="Negative tail", xlabel="Depth x (€/MWh)", ylabel="Share of hours with a price below −x", xscale="log", yscale="log", xlim=(0.5, 600), ylim=(1e-4, 0.1))
axs[1].set_xticks([100, 200, 500, 1000], ["100", "200", "500", "1000"])
axs[2].set_xticks([1, 10, 100, 500], ["1", "10", "100", "500"])
for a in axs[1:]:
    a.minorticks_off()
axs[0].legend()
save(fig, "02_distribution_and_tails")

# 3 ---- calendar
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.7))
m = year >= 2023
for ax, (k, (y, c, t)) in zip(axs, EV.items()):
    h = np.array([[100 * y[m & (days.month == mo)][:, hr].mean() for hr in range(24)] for mo in range(1, 13)])
    im = ax.imshow(h, aspect="auto", cmap=LinearSegmentedColormap.from_list(k, ["#ffffff", c]), vmin=0)
    ax.set(title=f"{t.split(' (')[0]} prices, 2023–2026", xlabel="Delivery hour", xticks=range(0, 24, 3), yticks=range(12), yticklabels=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.9)
    cb.set_label("Share of hours (%)")
    cb.outline.set_visible(False)
save(fig, "03_calendar")

# 4 ---- frequency per year
fig, axs = plt.subplots(1, 2, figsize=(9, 3.1))
for ax, (k, (y, c, t)) in zip(axs, EV.items()):
    n = [int(y[year == v].sum()) for v in range(2019, 2027)]
    dd = [int(y[year == v].max(1).sum()) for v in range(2019, 2027)]
    ax.bar(range(8), n, 0.62, color=c)
    for i, (a, b) in enumerate(zip(n, dd)):
        ax.text(i, a + max(n) * 0.015, f"{a} h\n{b} d", ha="center", fontsize=7.5, color=MUTED)
    ax.set(title=t.split(" (")[0] + " prices", xticks=range(8), xticklabels=[*range(2019, 2026), "2026*"], ylabel="Hours per year", ylim=(0, max(n) * 1.2))
    ax.grid(axis="x", visible=False)
save(fig, "04_events_per_year", "h = hours, d = days with at least one such hour. * to 26 December.")

# 5 ---- episodes and clustering
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3))
for k, (y, c, t) in EV.items():
    e = events.episodes(y, P, days, u if k == "high" else 0)
    s = np.sort(e.hours.to_numpy())
    axs[0].step(s, 1 - np.arange(len(s)) / len(s), where="post", color=c, label=t.split(" (")[0])
    d = y[year >= 2019].max(1)
    gap = np.sort(np.diff(np.flatnonzero(d)))
    axs[1].step(gap, 1 - np.arange(len(gap)) / len(gap), where="post", color=c)
    axs[2].plot(range(1, 15), [100 * d[j:][d[:-j] == 1].mean() for j in range(1, 15)], "o-", ms=4, color=c)
    axs[2].axhline(100 * d.mean(), color=c, lw=1, ls=":")
    axs[1].plot(np.arange(1, 60), (1 - d.mean()) ** (np.arange(1, 60) - 1), color=c, lw=1, ls=":")
axs[0].set(title="Length of an episode", xlabel="Consecutive hours", ylabel="Share of episodes at least this long", xscale="log", yscale="log", xticks=[1, 2, 5, 10, 30], xticklabels=["1", "2", "5", "10", "30"])
axs[1].set(title="Days between event days", xlabel="Days", ylabel="Share of gaps at least this long", xscale="log", yscale="log", xticks=[1, 2, 5, 10, 50, 150], xticklabels=["1", "2", "5", "10", "50", "150"], ylim=(1e-3, 1.2))
axs[2].set(title="After an event day", xlabel="Days later", ylabel="Chance of another event day (%)", ylim=(0, None), xticks=[1, 3, 5, 7, 9, 11, 13])
for a in axs[:2]:
    a.minorticks_off()
axs[0].legend()
save(fig, "05_episodes_and_clustering", "Dotted: what events spread at random would give. 2019–2026.")

# 6 ---- residual demand
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8), width_ratios=[1.25, 1])
m = year >= 2024
n, hi, ne = m[:, None] & (yh == 0) & (yn == 0), m[:, None] & (yh == 1), m[:, None] & (yn == 1)
for s, c, l in ((n, "#b8bec7", "Normal"), (ne, NEG, "Negative"), (hi, HIGH, "High")):
    axs[0].scatter(resid[s], P[s], s=3, color=c, alpha=0.35 if l == "Normal" else 0.6, lw=0, label=l, rasterized=True)
axs[0].set(title="Price against residual demand, 2024–2026", xlabel="Forecast demand − forecast wind and solar (GW)", ylabel="Price (€/MWh, compressed scale)")
axs[0].set_yscale("symlog", linthresh=100)
axs[0].set_yticks([-500, -100, -50, 0, 50, 100, 200, 500, 900], ["−500", "−100", "−50", "0", "50", "100", "200", "500", "900"])
axs[0].minorticks_off()
axs[0].legend(markerscale=4, loc="upper left")
g = np.linspace(-45, 85, 300)
for s, c, l in ((n, "#8d9db0", "Normal"), (ne, NEG, "Negative"), (hi, HIGH, "High")):
    axs[1].plot(g, gaussian_kde(resid[s])(g), color=c, label=l)
axs[1].set(title="Residual demand in each kind of hour", xlabel="Residual demand (GW)", ylabel="Density (kernel estimate)")
axs[1].legend()
save(fig, "06_residual_demand")
