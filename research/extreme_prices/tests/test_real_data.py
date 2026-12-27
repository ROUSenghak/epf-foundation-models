"""Checks on the actual dataset and saved forecasts (skipped if the data folder is absent)."""
import numpy as np
import pandas as pd
import pytest

from extreme import features
from extreme.data import dst_days, load_forecast
from extreme.paths import OLD


def test_calendar(real):
    gap = pd.date_range(real.days[0], real.days[-1]).difference(real.days)
    assert list(gap) == [pd.Timestamp("2020-01-31")] and real.days.is_monotonic_increasing
    assert np.isfinite(real.price).all() and all(np.isfinite(v).all() for v in real.covariates.values())


def test_clock_change_days(real):
    d = dst_days(real.days)
    assert set(real.days[d == 1]) >= {pd.Timestamp("2024-10-27"), pd.Timestamp("2025-10-26")}
    assert set(real.days[d == -1]) >= {pd.Timestamp("2024-03-31"), pd.Timestamp("2025-03-30")}


def test_holidays():
    d = pd.DatetimeIndex(["2024-03-29", "2024-04-01", "2025-06-09", "2026-05-14", "2024-10-31", "2025-12-25"])
    assert features.german_holidays(d).tolist() == [True, True, True, True, False, True]


@pytest.mark.parametrize("model,mae", [("lear", 19.03), ("chronos", 15.04), ("tabpfn", 14.26), ("dnn", 16.28), ("naive", 39.94)])
def test_published_2026_errors_are_reproduced(real, model, mae):
    p, _ = load_forecast(model, real)
    pos = real.positions("2026-01-01", "2026-12-31")
    assert abs(np.abs(p[pos] - real.price[pos]).mean() - mae) < 0.006


def test_quantiles_are_ordered(real):
    for m in ("chronos", "tabpfn"):
        q = load_forecast(m, real)[1]
        q = q[np.isfinite(q[..., 0])]
        assert (np.diff(q, axis=-1) >= -1e-6).all()


def test_20_january_2025(real):
    d = real.pos("2025-01-20")
    mix = (load_forecast("chronos", real)[0] + load_forecast("tabpfn", real)[0]) / 2
    assert real.price[d, 17] == 583.40 and round(mix[d, 17]) == 221


def test_original_results_untouched():
    s = pd.read_csv(OLD / "final_test_2026" / "scores.csv", index_col=0)
    assert s.loc["mix", "MAE"] == 13.74
