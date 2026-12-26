"""LEAR averaged over four training windows (56, 84, 1092, 1456 days; Lago et al. 2021), re-trained every 7 days,
or every day with --daily (about 7 times slower).

    PYTHONPATH=src python scripts/11_lear_4windows.py 2024 2025
    PYTHONPATH=src python scripts/11_lear_4windows.py 2026 --daily
"""
import sys
import warnings

import numpy as np
from sklearn.linear_model import Lasso, LassoLarsIC

from epf import baselines, config, data, forecasts

WINDOWS = (56, 84, 1092, 1456)


def fit_predict_hour(x_train, y_train, x_test):
    warnings.simplefilter("ignore")
    # with fewer days than inputs the noise variance cannot be estimated, so use the variance of the target
    noise = None if len(y_train) > x_train.shape[1] + 1 else float(np.var(y_train))
    alpha = LassoLarsIC(criterion="aic", max_iter=2500, noise_variance=noise).fit(x_train, y_train).alpha_
    return Lasso(alpha=max(alpha, 1e-6), max_iter=2500).fit(x_train, y_train).predict(x_test)


def forecast(md, positions, windows=WINDOWS, every=7):
    baselines._fit_predict_hour = fit_predict_hour
    return np.mean([baselines.lear_forecast(md, positions, calibration_days=w, recalibrate_every=every, n_jobs=4,
                                            verbose=False) for w in windows], axis=0)


if __name__ == "__main__":
    config.use_market("DE_RECENT")
    md = data.load_market()
    daily = "--daily" in sys.argv
    for year in [a for a in sys.argv[1:] if a != "--daily"]:
        pos = md.positions(f"{year}-01-01", f"{year}-12-31")
        p = forecast(md, pos, every=1 if daily else 7)
        out = config.FORECAST_DIR.parent / "second_year" / f"lear_4windows{'_daily' if daily else ''}_{year}.parquet"
        forecasts.make_frame(md, pos, p, "lear_4win_daily" if daily else "lear_4win").to_parquet(out, index=False)
        print(year, "saved", len(pos), "days")      # no error shown: the test year is scored once, by 13_test_year.py
