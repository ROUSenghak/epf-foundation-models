"""Figures for the EDA, the results and the signature experiments, in the style of the Chronos-2 paper (see figstyle.py)."""

from __future__ import annotations

import io

import matplotlib
try:
    get_ipython()  # noqa: F821 — defined in IPython/Jupyter
    _IN_NOTEBOOK = True
except NameError:
    _IN_NOTEBOOK = False
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .figstyle import COLOR, DIVERGING, INK, MUTED, PURPLES, SOURCE, frame     # noqa: F401 (also used by the notebooks)

MODEL_ORDER = ["naive", "lear", "lightgbm", "chronos2_zs_univariate", "chronos2_zs_covariates",
               "chronos2_ft_3m", "chronos2_ft_12m", "chronos2_ft_48m"]
LABELS = {
    "naive": "Naive", "lear": "LEAR", "lightgbm": "LightGBM",
    "chronos2_zs_univariate": "Chronos-2 zero-shot (price only)",
    "chronos2_zs_covariates": "Chronos-2 zero-shot + covariates",
    "chronos2_ft_3m": "Chronos-2 LoRA, 3 months", "chronos2_ft_12m": "Chronos-2 LoRA, 12 months",
    "chronos2_ft_48m": "Chronos-2 LoRA, 48 months",
    "chronos2_zs_covariates_ctx21d": "Chronos-2 zero-shot + cov., 21-day context",
    "chronos2_zs_covariates_ctx341d": "Chronos-2 zero-shot + cov., 341-day context",
}

# One colour per model; the versions of Chronos-2 are shades of its blue.
COLORS = {"naive": COLOR["naive"], "lear": COLOR["lear"], "lightgbm": COLOR["dnn"], "chronos2_zs_univariate": "#8fc1de", "chronos2_zs_covariates": COLOR["chronos"],
          "chronos2_ft_3m": "#5b8fb0", "chronos2_ft_12m": "#2f5f80", "chronos2_ft_48m": "#003a5c"}
MARKERS = {"naive": "v", "lear": "o", "lightgbm": "P", "chronos2_zs_univariate": "d", "chronos2_zs_covariates": "s",
           "chronos2_ft_3m": "^", "chronos2_ft_12m": "X", "chronos2_ft_48m": "D"}
DOTS = {"ms": 5, "mec": "white", "mew": 0.6}                          # markers on lines
WIND, LOAD, EVENT, OTHER = "#47a2de", "#009e73", "#d1495b", "#bdbdbd"      # wind + solar, demand, extreme prices, not highlighted


def label(model: str) -> str:
    return LABELS.get(model, model)


def ordered(models) -> list[str]:
    models = list(models)
    known = [m for m in MODEL_ORDER if m in models]
    return known + sorted(m for m in models if m not in known)


def save(fig, name: str, boxes=None) -> None:
    """Draw the rounded boxes (see figstyle.frame), show the figure in a notebook, then write it to FIG_DIR and close it."""
    frame(fig, SOURCE if config.MARKET == "DE_RECENT" else "", boxes)
    if _IN_NOTEBOOK:
        from IPython.display import Image, display
        picture = io.BytesIO()                       # not display(fig): Jupyter would crop the edges of the boxes
        fig.savefig(picture, dpi=130)
        display(Image(picture.getvalue()))
    config.ensure_dirs()
    path = config.FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved {path}")


# ---------------------------------------------------------------- EDA

def eda_plots(raw: pd.DataFrame) -> None:
    price = raw["price"]

    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    ax.hist(price.clip(-50, 150), bins=120, color=COLOR["mix"])
    ax.axvline(0, color=INK, lw=0.9, ls="--")
    neg = (price < 0).sum()
    ax.set(title=f"Hourly day-ahead prices ({neg:,} hours below zero)", xlabel="Price (€/MWh), values outside −50 to 150 put at the edges",
           ylabel="Hours")
    save(fig, "eda_price_distribution")

    prof = price.groupby([price.index.dayofweek, price.index.hour]).mean().unstack(0)
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    shades = [*PURPLES(np.linspace(0.35, 1, 5)), "#e69f00", "#d55e00"]
    for d, marker in zip(prof.columns, "osD^vPX"):
        ax.plot(prof.index, prof[d], color=shades[d], marker=marker, markevery=3, label=names[d], **DOTS)
    ax.set(title="Average price by hour and weekday", xlabel="Hour of the day", ylabel="Price (€/MWh)", xticks=range(0, 24, 4))
    ax.legend(ncol=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), columnspacing=1.2)
    save(fig, "eda_daily_weekly_profile")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    sample = raw.sample(min(20000, len(raw)), random_state=0)
    for ax, col, color, name in zip(axes, ["res_fc", "load_fc"], [WIND, LOAD], ["Wind + solar forecast (GW)", "Demand forecast (GW)"]):
        ax.scatter(sample[col] / 1000, sample["price"], s=3, alpha=0.2, color=color, lw=0, rasterized=True)
        ax.set(title="Price against the " + name[0].lower() + name[1:-5], xlabel=name, ylim=(-60, 160))
    axes[0].set_ylabel("Price (€/MWh)")
    save(fig, "eda_price_vs_covariates")


# ---------------------------------------------------------------- results

def learning_curve(scores: pd.DataFrame) -> None:
    """MAE vs. months of fine-tuning data, with zero-shot and LEAR as flat reference lines."""
    s = scores[scores["regime"] == "all"].set_index("model")["MAE"]
    ft = {int(m.split("_")[-1][:-1]): v for m, v in s.items() if m.startswith("chronos2_ft_")}
    if not ft:
        return
    fig, ax = plt.subplots(figsize=(6.6, 4))
    months = sorted(ft)
    ax.plot(months, [ft[m] for m in months], color="#003a5c", marker="D", label="Chronos-2 + LoRA", **DOTS)
    for m, ls in {"chronos2_zs_covariates": "--", "lear": ":", "naive": "-."}.items():
        if m in s:
            ax.axhline(s[m], color=COLORS[m], ls=ls, label=label(m))
    ax.set_xscale("log")
    ax.set_xticks(months, [str(m) for m in months])
    ax.minorticks_off()
    ax.set(title=f"Error after fine-tuning, {config.TEST_START[:4]}", xlabel="Months of fine-tuning data", ylabel="Mean absolute error (€/MWh)")
    ax.legend()
    save(fig, "learning_curve")


def regime_bars(scores: pd.DataFrame, metric: str = "MAE") -> None:
    regimes = [r for r in ["all", "peak", "offpeak", "high_res", "spike", "negative"] if r in set(scores["regime"])]
    names = {"all": "All hours", "peak": "Peak", "offpeak": "Off-peak", "high_res": "Windy or sunny", "spike": "Price spikes", "negative": "Prices below zero"}
    models = ordered(scores["model"].unique())
    piv = scores.pivot(index="regime", columns="model", values=metric).reindex(regimes)[models]
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    width = 0.84 / len(models)
    for i, m in enumerate(models):
        ax.bar(np.arange(len(regimes)) + i * width, piv[m], width, color=COLORS.get(m, OTHER), label=label(m))
    ax.set_xticks(np.arange(len(regimes)) + 0.42 - width / 2, [names[r] for r in regimes])
    ax.grid(False, axis="x")
    ax.set(title=f"{metric} by type of hour, {config.TEST_START[:4]}", ylabel=f"{metric} (€/MWh)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    save(fig, f"regime_{metric.lower()}")


def example_day(fc: pd.DataFrame, day, models: list[str]) -> None:
    """Actual price vs. each model's median and 10-90% band for one day."""
    day = pd.Timestamp(day)
    fig, ax = plt.subplots(figsize=(6.6, 4))
    first = True
    for m in models:
        g = fc[(fc["model"] == m) & (pd.to_datetime(fc["day"]) == day)].sort_values("hour")
        if g.empty:
            continue
        if first:
            ax.plot(g["hour"], g["actual"], color=INK, lw=1.9, label="Real price", zorder=3)
            first = False
        ax.plot(g["hour"], g["point"], color=COLORS.get(m, OTHER), marker=MARKERS.get(m, "o"), markevery=3, label=label(m), **DOTS)
        if g[config.QCOLS[0]].notna().all():
            ax.fill_between(g["hour"], g[config.QCOLS[0]], g[config.QCOLS[-1]], color=COLORS.get(m, OTHER), alpha=0.18, lw=0)
    ax.set(title=f"{day:%-d %B %Y} (bands: 10%–90% interval)", xlabel="Hour of the day", ylabel="Price (€/MWh)", xticks=range(0, 24, 4))
    ax.legend()
    save(fig, f"example_day_{day.date()}")


def merit_order_plot(responses: pd.DataFrame, reference: pd.DataFrame | None = None) -> None:
    """Average change in predicted daily price vs. scaling of the wind/solar forecast."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, level in zip(axes, ["low load", "high load"]):
        sub = responses[responses["load_level"] == level]
        for model, g in sub.groupby("model"):
            curve = g.groupby("factor")["delta"].mean()
            ax.plot((curve.index - 1) * 100, curve.values, color=COLORS.get(model, OTHER), marker=MARKERS.get(model, "o"), label=label(model), **DOTS)
        if reference is not None:
            ax.plot((reference["factor"] - 1) * 100, reference["delta"], color=INK, ls="--", lw=1, label=f"Market (OLS on {config.VAL_START[:4]})")
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set(title={"low load": "Days with low demand", "high load": "Days with high demand"}[level], xlabel="Change in wind + solar forecast (%)")
    axes[0].set_ylabel("Change in predicted daily price (€/MWh)")
    axes[0].legend()
    save(fig, "merit_order_response")


def heatmap(values: pd.DataFrame, name: str, title: str, bar: str, cmap, vmin: float, vmax: float, fmt: str = "{:.2f}", bold=None) -> None:
    """A table drawn in colours, one row per model. `bold` says which values to print in bold."""
    fig, ax = plt.subplots(figsize=(3.4 + 0.72 * values.shape[1], 1.5 + 0.38 * len(values)))
    im = ax.imshow(values.astype(float), aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    turned = max(len(str(c)) for c in values.columns) > 10
    ax.set_xticks(range(values.shape[1]), values.columns, **({"rotation": 38, "ha": "right", "rotation_mode": "anchor"} if turned else {}))
    ax.set_yticks(range(len(values)), values.index)
    ax.grid(False)
    ax.spines[:].set_visible(False)
    for (i, j), v in np.ndenumerate(values.to_numpy(dtype=float)):
        if np.isfinite(v):
            dark = np.dot(im.cmap(im.norm(v))[:3], [0.299, 0.587, 0.114]) < 0.55
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8, color="white" if dark else INK, fontweight="bold" if bold and bold(v) else "normal")
    fig.colorbar(im, ax=ax, label=bar, shrink=0.9).outline.set_visible(False)
    ax.set_title(title)
    save(fig, name)
