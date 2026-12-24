"""Step 6 (CPU): results tables, significance tests and figures from all saved forecasts.

    python scripts/06_report.py
"""

import argparse

import numpy as np
import pandas as pd

from epf import config, data, forecasts, metrics, plots


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--market", default="DE_RECENT")
    parser.add_argument("--include-quick", action="store_true")
    args = parser.parse_args()
    config.use_market(args.market)
    config.ensure_dirs()

    md = data.load_market(args.market)
    fc = forecasts.load_all()
    if not args.include_quick:
        fc = fc[~fc["model"].str.endswith("_quick")]

    # keep only days every model covers, so all models are scored on the same rows
    days_per_model = fc.groupby("model")["day"].apply(lambda s: set(pd.to_datetime(s)))
    common = set.intersection(*days_per_model.tolist())
    fc = fc[pd.to_datetime(fc["day"]).isin(common)].copy()
    print(f"{fc['model'].nunique()} models, {len(common)} common days")

    # attach the wind/solar forecast for the high-renewables regime
    day_idx = md.days.get_indexer(pd.to_datetime(fc["day"]))
    fc["res_fc"] = md.covariates["res_fc"][day_idx, fc["hour"].to_numpy()] if "res_fc" in md.covariates else np.nan

    # regime thresholds from VALIDATION year (never test; training includes the crisis for DE_RECENT)
    val = md.positions(config.VAL_START, config.VAL_END)
    spike_thr = float(np.quantile(md.price[val], 0.95))
    res_thr = float(np.quantile(md.covariates["res_fc"][val], 0.80)) if "res_fc" in md.covariates else None
    print(f"Spike threshold {spike_thr:.1f} EUR/MWh, high wind/solar threshold {res_thr:.0f} MW (from validation year)")

    scores = metrics.score_table(fc, spike_thr, res_thr)
    scores.to_csv(config.TABLE_DIR / "scores_by_regime.csv", index=False)

    models = plots.ordered(fc["model"].unique())
    overall = scores[scores["regime"] == "all"].set_index("model").loc[models]
    cols = ["MAE", "rMAE", "RMSE", "CRPS", "coverage80"]
    print("\nOverall, test year:\n", overall[cols].round(3).to_string())
    test_year = config.TEST_START[:4]
    with open(config.TABLE_DIR / "results.md", "w") as f:
        f.write(f"## Overall (test year {test_year})\n\n" + overall[cols].round(3).to_markdown() + "\n\n")
        for metric in ["MAE", "coverage80"]:
            piv = scores.pivot(index="model", columns="regime", values=metric).loc[models].round(3)
            f.write(f"## {metric} by regime\n\n" + piv.to_markdown() + "\n\n")

    dm = metrics.dm_matrix(fc, models)
    dm.to_csv(config.TABLE_DIR / "dm_pvalues.csv")
    print("\nDiebold-Mariano p-values (small = column model beats row model):\n", dm.round(3).to_string())

    plots.learning_curve(scores)
    plots.regime_bars(scores, "MAE")
    # example days: the most extreme spike day and the most negative day of the test period
    daily = fc[fc["model"] == models[0]].groupby("day")["actual"]
    show = [m for m in ["lear", "chronos2_zs_covariates", "chronos2_ft_48m"] if m in models]
    plots.example_day(fc, daily.max().idxmax(), show)
    plots.example_day(fc, daily.min().idxmin(), show)


if __name__ == "__main__":
    main()
