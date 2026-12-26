"""Visual poster (16:9): one circle per model, every hour of 2025, brighter = bigger miss. 2026 is not used.

    PYTHONPATH=src python scripts/18_visual_poster.py   # writes results/DE_RECENT/figures/story/27_visual_poster.png and .pdf

Every number is computed from the forecasts, and the asserts stop the script if a sentence is no longer true.
"""
import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from epf import forecasts

spec = importlib.util.spec_from_file_location("stage", Path(__file__).with_name("15_stage_plots.py"))
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)

W, H, L = 16, 9, 0.6                                        # inches; L is the left margin
NIGHT, WHITE, SOFT = "#0b0e18", "#f6f3ea", "#a9adbb"
GLOW = LinearSegmentedColormap.from_list("glow", ["#141827", "#43243f", "#93363f", "#e2682c", "#ffb84d", "#fff6d0"])
TOP = 60                                                    # EUR/MWh shown at full brightness
HOLE = 11                                                   # empty rings in the centre, to hold the number


def disc(fig, x, y, d, err):
    """Days run clockwise from 1 January at the top, hours run from the inner ring (00:00) to the edge (24:00)."""
    ax = fig.add_axes([x / W, 1 - (y + d) / H, d / W, d / H], projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.pcolormesh(np.linspace(0, 2 * np.pi, len(err) + 1), HOLE + np.arange(25), err.T, cmap=GLOW, vmin=0, vmax=TOP, rasterized=True)
    ax.set_ylim(0, HOLE + 24)
    ax.axis("off")
    return ax


def main():
    P, T = stage.all_points()
    real = T[2025]
    fc = forecasts.load_all()
    chronos = lambda n: np.abs(stage.points(fc[fc.model == f"chronos2_{n}"]) - real)
    E = {k: np.abs(P[k, 2025] - real) for k in ("naive", "lear", "mix")}
    E |= {"prices": chronos("zs_univariate"), "inputs": chronos("zs_covariates"), "tuned": chronos("ft_48m")}
    mae = {k: e.mean() for k, e in E.items()}
    assert mae["tuned"] > mae["inputs"] and min(mae, key=mae.get) == "mix"

    fig = plt.figure(figsize=(W, H), facecolor=NIGHT)

    def put(x, y, s, size, color=WHITE, **k):
        return fig.text(x / W, 1 - y / H, s, fontsize=size, color=color, va="baseline", **k)

    # ---- left: title and how to read it
    for i, s in enumerate(("Every light", "is a mistake")):
        put(L, 1.35 + 0.68 * i, s, 45, fontweight="bold")
    for i, s in enumerate(("Six ways to predict Germany’s", "electricity prices, one day ahead.", "The darker the circle, the better.")):
        put(L, 2.62 + 0.33 * i, s, 17, SOFT)

    ky, kd = 4.15, 2.0
    ax = disc(fig, L + 0.45, ky, kd, np.zeros((365, 24)))
    t = np.linspace(0, 2 * np.pi, 300)
    for r in (HOLE, HOLE + 24):
        ax.plot(t, np.full(300, r), color=SOFT, lw=0.8, clip_on=False)
    cx, cy = L + 0.45 + kd / 2, ky + kd / 2
    put(cx, ky - 0.09, "January", 12, SOFT, ha="center")
    put(cx, ky + kd + 0.22, "July", 12, SOFT, ha="center")
    put(cx + kd / 2 + 0.09, cy + 0.05, "April", 12, SOFT)
    put(cx - kd / 2 - 0.09, cy + 0.05, "Oct", 12, SOFT, ha="right")
    put(cx, cy + 0.05, "error", 12, WHITE, ha="center")
    ax.annotate("", (np.pi / 4, HOLE + 23), (np.pi / 4, HOLE + 1), arrowprops=dict(arrowstyle="->", color=WHITE, lw=1.3))
    put(cx + 0.86, cy - 0.76, "00:00 to 24:00", 12, WHITE)

    bar = fig.add_axes([L / W, 1 - 7.22 / H, 3.35 / W, 0.15 / H])
    bar.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=GLOW)
    bar.axis("off")
    put(L, 7.49, "Spot on", 12, SOFT)
    put(L + 3.35, 7.49, f"€{TOP} off or more", 12, SOFT, ha="right")

    # ---- right: the six circles
    d, x0, gap = 3.42, 4.98, 0.18
    cells = [("naive", "Copy past prices", "no model at all"),
             ("prices", "AI model, past prices only", "Chronos-2"),
             ("lear", "Standard model", "LEAR, re-trained weekly"),
             ("inputs", "AI + better information", "demand, wind and solar forecasts"),
             ("tuned", "AI + extra training", "same forecasts, 4 years of prices"),
             ("mix", "Two AI models together", "Chronos-2 and TabPFN-2, averaged")]
    for i, (k, name, what) in enumerate(cells):
        x, y = x0 + (i % 3) * (d + gap), 0.40 + (i // 3) * 4.18
        disc(fig, x, y, d, E[k])
        c = x + d / 2
        put(c, y + d / 2 + 0.11, f"€{mae[k]:.1f}", 23, fontweight="bold", ha="center")
        put(c, y + d + 0.27, name, 15, fontweight="bold", ha="center")
        put(c, y + d + 0.50, what, 11.5, SOFT, ha="center")

    put(L, 8.05, "Number: average error per MWh, 2025.", 11.5, SOFT)
    put(L, 8.31, "Data: Bundesnetzagentur | SMARD.de (CC BY 4.0)", 9.5, SOFT)
    put(L, 8.51, "Built with PriorLabs-TabPFN", 9.5, SOFT)

    out = stage.RESULTS / "figures" / "story" / "27_visual_poster"
    fig.savefig(f"{out}.png", dpi=240, facecolor=NIGHT)
    fig.savefig(f"{out}.pdf", dpi=400, facecolor=NIGHT)
    print({k: (round(float(v), 2), f"{100 * (E[k] >= TOP).mean():.1f}% at full brightness") for k, v in mae.items()})


if __name__ == "__main__":
    main()
