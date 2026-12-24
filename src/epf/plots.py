"""Figures for the EDA, the results and the signature experiments."""

from __future__ import annotations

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

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})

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


def label(model: str) -> str:
    return LABELS.get(model, model)


def ordered(models) -> list[str]:
    models = list(models)
    known = [m for m in MODEL_ORDER if m in models]
    return known + sorted(m for m in models if m not in known)


def save(fig, name: str) -> None:
    """Show the figure inline (in a notebook), then write it to FIG_DIR and close it."""
    if _IN_NOTEBOOK:
        from IPython.display import display
        display(fig)
    config.ensure_dirs()
    path = config.FIG_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


# ---------------------------------------------------------------- EDA

def eda_plots(raw: pd.DataFrame) -> None:
    price = raw["price"]

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(price.clip(-50, 150), bins=120, color="#3b6ea5")
    ax.axvline(0, color="#c0392b", lw=1)
    neg = (price < 0).sum()
    ax.set(title=f"Day-ahead price distribution ({neg} negative hours)", xlabel="EUR/MWh (clipped to [-50, 150])",
           ylabel="Hours")
    save(fig, "eda_price_distribution")

    prof = price.groupby([price.index.dayofweek, price.index.hour]).mean().unstack(0)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    for d in prof.columns:
        ax.plot(prof.index, prof[d], label=names[d], lw=2 if d >= 5 else 1)
    ax.set(title="Average price by hour and weekday", xlabel="Hour", ylabel="EUR/MWh")
    ax.legend(ncol=7, fontsize=8, frameon=False, loc="upper left")
    save(fig, "eda_daily_weekly_profile")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    sample = raw.sample(min(20000, len(raw)), random_state=0)
    axes[0].scatter(sample["res_fc"] / 1000, sample["price"], s=2, alpha=0.2, color="#2e8b57")
    axes[0].set(title="Price vs. wind + solar forecast", xlabel="GW", ylabel="EUR/MWh")
    axes[1].scatter(sample["load_fc"] / 1000, sample["price"], s=2, alpha=0.2, color="#b8860b")
    axes[1].set(title="Price vs. load forecast (Amprion zone)", xlabel="GW")
    for ax in axes:
        ax.set_ylim(-60, 160)
    save(fig, "eda_price_vs_covariates")


# ---------------------------------------------------------------- results

def learning_curve(scores: pd.DataFrame) -> None:
    """MAE vs. months of fine-tuning data, with zero-shot and LEAR as flat reference lines."""
    s = scores[scores["regime"] == "all"].set_index("model")["MAE"]
    ft = {int(m.split("_")[-1][:-1]): v for m, v in s.items() if m.startswith("chronos2_ft_")}
    if not ft:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4))
    months = sorted(ft)
    ax.plot(months, [ft[m] for m in months], "o-", color="#c0392b", lw=2, label="Chronos-2 + LoRA")
    refs = {"chronos2_zs_covariates": ("#3b6ea5", "--"), "lear": ("#555555", ":"), "naive": ("#999999", "-.")}
    for m, (c, ls) in refs.items():
        if m in s:
            ax.axhline(s[m], color=c, ls=ls, label=label(m))
    ax.set_xscale("log")
    ax.set_xticks(months, [str(m) for m in months])
    test_year = config.TEST_START[:4]
    ax.set(title=f"Does fine-tuning pay off? Test MAE, {test_year}", xlabel="Months of fine-tuning data",
           ylabel="MAE (EUR/MWh)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "learning_curve")


def regime_bars(scores: pd.DataFrame, metric: str = "MAE") -> None:
    regimes = [r for r in ["all", "peak", "offpeak", "high_res", "spike", "negative"] if r in set(scores["regime"])]
    models = ordered(scores["model"].unique())
    piv = scores.pivot(index="regime", columns="model", values=metric).reindex(regimes)[models]
    fig, ax = plt.subplots(figsize=(10, 4))
    width = 0.8 / len(models)
    for i, m in enumerate(models):
        ax.bar(np.arange(len(regimes)) + i * width, piv[m], width, label=label(m))
    ax.set_xticks(np.arange(len(regimes)) + 0.4 - width / 2, regimes)
    test_year = config.TEST_START[:4]
    ax.set(title=f"{metric} by regime, test year {test_year}", ylabel=f"{metric} (EUR/MWh)")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    save(fig, f"regime_{metric.lower()}")


def example_day(fc: pd.DataFrame, day, models: list[str]) -> None:
    """Actual price vs. each model's median and 10-90% band for one day."""
    day = pd.Timestamp(day)
    fig, ax = plt.subplots(figsize=(7, 4))
    first = True
    for m in models:
        g = fc[(fc["model"] == m) & (pd.to_datetime(fc["day"]) == day)].sort_values("hour")
        if g.empty:
            continue
        if first:
            ax.plot(g["hour"], g["actual"], "k-", lw=2.5, label="Actual")
            first = False
        line, = ax.plot(g["hour"], g["point"], lw=1.5, label=label(m))
        if g[config.QCOLS[0]].notna().all():
            ax.fill_between(g["hour"], g[config.QCOLS[0]], g[config.QCOLS[-1]], color=line.get_color(), alpha=0.15)
    ax.set(title=f"Forecasts for {day.date()} (bands: 10-90%)", xlabel="Hour", ylabel="EUR/MWh")
    ax.legend(frameon=False, fontsize=8)
    save(fig, f"example_day_{day.date()}")


def merit_order_plot(responses: pd.DataFrame, reference: pd.DataFrame | None = None) -> None:
    """Average change in predicted daily price vs. scaling of the wind/solar forecast."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, level in zip(axes, ["low load", "high load"]):
        sub = responses[responses["load_level"] == level]
        for model, g in sub.groupby("model"):
            curve = g.groupby("factor")["delta"].mean()
            ax.plot((curve.index - 1) * 100, curve.values, "o-", label=label(model))
        if reference is not None:
            val_year = config.VAL_START[:4]
            ax.plot((reference["factor"] - 1) * 100, reference["delta"], "k--", lw=1, label=f"Market (OLS on {val_year})")
        ax.axhline(0, color="#999", lw=0.8)
        ax.set(title=f"{level.capitalize()} days", xlabel="Change in wind + solar forecast (%)")
    axes[0].set_ylabel("Change in predicted daily mean price (EUR/MWh)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Does the model respond to wind and solar like the merit order?")
    save(fig, "merit_order_response")
