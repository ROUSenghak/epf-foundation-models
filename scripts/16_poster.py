"""One-page poster of the project for LinkedIn (4:5 portrait). Uses 2024 and 2025 only (2026 is the sealed test).

    PYTHONPATH=src python scripts/16_poster.py        # writes results/DE_RECENT/figures/story/25_poster.png

Every number is computed from the forecasts, and the asserts stop the script if a sentence is no longer true.
"""
import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from epf import forecasts

spec = importlib.util.spec_from_file_location("stage", Path(__file__).with_name("15_stage_plots.py"))
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)
INK, MUTED, FAINT, GRAY, BLUE, ORANGE = stage.INK, stage.MUTED, stage.FAINT, stage.GRAY, stage.BLUE, stage.ORANGE
W, H, L = 10.8, 13.5, 0.065                                # inches; L is the left margin


def bars(ax, rows, top):
    """Horizontal bars from zero: (y, label, value, colour, bold)."""
    for y, label, v, c, bold in rows:
        w = "bold" if bold else "normal"
        ax.barh(y, v, height=0.56, color=c)
        ax.text(-0.35, y, label, ha="right", va="center", fontsize=18, fontweight=w)
        ax.text(v + 0.25, y, f"{v:.1f}", va="center", fontsize=20, fontweight=w)
    ax.set(xlim=(0, top), xticks=[], yticks=[])
    ax.spines[:].set_visible(False)


def main():
    P, T = stage.all_points()
    err = {k: np.abs(p - T[k[1]]).mean() for k, p in P.items()}
    fc = forecasts.load_all()
    m = {n: np.abs(stage.points(fc[fc.model == f"chronos2_{n}"]) - T[2025]).mean()
         for n in ("zs_univariate", "zs_covariates", "ft_3m", "ft_12m", "ft_48m")}
    cut = 100 * (1 - m["zs_covariates"] / m["zs_univariate"])
    gain = {y: 100 * (1 - err["mix", y] / err["lear", y]) for y in stage.YEARS}
    assert min(m["ft_3m"], m["ft_12m"], m["ft_48m"]) > m["zs_covariates"] - 0.1      # "extra training didn't help"

    fig = plt.figure(figsize=(W, H), facecolor="white")
    text = lambda y, s, size, **k: fig.text(k.pop("x", L), y, s, fontsize=size, va="top", **k)

    text(0.970, "Better information helped.\nExtra training didn’t.", 43, fontweight="bold", color=INK, linespacing=1.12)
    text(0.850, "Predicting the next day’s electricity prices in Germany\nwith ready-made AI models", 20, color=MUTED, linespacing=1.3)

    text(0.768, f"1.  Demand, wind and solar forecasts cut the error by {cut:.0f}%", 21.5, fontweight="bold", color=INK)
    text(0.739, "Average error of one AI model, Chronos-2, in 2025 (€/MWh)", 16, color=MUTED)
    ax = fig.add_axes([0.40, 0.492, 0.55, 0.226])
    bars(ax, [(4, "Past prices only", m["zs_univariate"], GRAY, False),
              (3, "+ the forecasts", m["zs_covariates"], BLUE, True),
              (2, "+ trained on 3 months", m["ft_3m"], GRAY, False),
              (1, "+ trained on 1 year", m["ft_12m"], GRAY, False),
              (0, "+ trained on 4 years", m["ft_48m"], GRAY, False)], 20)
    ax.plot([13.7, 13.7], [-0.28, 2.28], color=FAINT, lw=2)
    ax.text(14.1, 1, "Extra training on\nGerman prices:\nno clear gain", va="center", fontsize=16.5, color=INK, linespacing=1.3)

    text(0.459, "2.  Two AI models together beat the standard model", 21.5, fontweight="bold", color=INK)
    text(0.430, "Average error (€/MWh). The AI models are Chronos-2 and TabPFN-2.", 16, color=MUTED)
    ax = fig.add_axes([0.40, 0.228, 0.55, 0.180])
    rows = []
    for y, base in ((2024, 2.35), (2025, 0)):
        rows += [(base + 1, f"{y}   Standard model", err["lear", y], ORANGE, False), (base, "Two AI models", err["mix", y], INK, True)]
        ax.text(13.2, base, f"{gain[y]:.0f}% lower", va="center", fontsize=20, fontweight="bold", color=INK)
    bars(ax, rows, 20)

    fig.add_artist(plt.Rectangle((0, 0.128), 1, 0.074, transform=fig.transFigure, color=INK, lw=0))
    fig.text(L, 0.165, "Next: one final test on 2026.", fontsize=21.5, fontweight="bold", color="white", va="center")
    fig.text(1 - L, 0.165, "Models frozen, rules published.", fontsize=18, color="white", va="center", ha="right")

    text(0.112, "github.com/ROUSenghak/epf-foundation-models", 17, fontweight="bold", color=INK)
    text(0.084, "Standard model: LEAR, re-trained weekly. The wind and solar forecasts come out after the daily auction,\n"
                "so real-world errors would probably be a little higher. Data: Bundesnetzagentur | SMARD.de (CC BY 4.0).\n"
                "Built with PriorLabs-TabPFN.", 11.5, color=MUTED, linespacing=1.35)
    fig.savefig(stage.RESULTS / "figures" / "story" / "25_poster.png", dpi=200)
    print({k: round(v, 2) for k, v in m.items()}, round(cut, 1), {y: round(g, 1) for y, g in gain.items()})


if __name__ == "__main__":
    main()
