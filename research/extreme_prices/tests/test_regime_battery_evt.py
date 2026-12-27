import numpy as np
import pandas as pd
import pytest

from extreme import battery, evt, regime


def test_battery_simple_day():
    p = np.r_[np.full(12, 10.0), np.full(12, 100.0)]
    s = battery.schedule(p, efficiency=1.0, cost=0)
    assert s @ p == pytest.approx(180) and s.sum() == pytest.approx(0)


def test_battery_constraints_with_negative_prices():
    rng = np.random.default_rng(0)
    for _ in range(10):
        s = battery.schedule(rng.normal(0, 80, 24))
        c, d, e = np.clip(-s, 0, None), np.clip(s, 0, None), np.sqrt(0.9)
        soc = np.cumsum(c * e - d / e)
        assert soc.min() > -1e-6 and soc.max() < 2 + 1e-6 and abs(soc[-1]) < 1e-6
        assert max(c.max(), d.max()) < 1 + 1e-6 and d.sum() / e < 2 + 1e-6


def test_no_forecast_beats_perfect_foresight_and_flat_prices_mean_no_trade():
    rng = np.random.default_rng(1)
    real = rng.normal(80, 40, (10, 24))
    assert (battery.profits(real, real) >= battery.profits(real + rng.normal(0, 30, real.shape), real) - 1e-6).all()
    assert np.abs(battery.schedule(np.full(24, 50.0))).max() < 1e-9


def test_alert_value_limits():
    y = np.r_[np.ones(10), np.zeros(90)].astype(bool)
    assert battery.alert_value(y, y.astype(float), [0.05, 0.5]) == pytest.approx([1, 1])
    assert battery.alert_value(y, np.zeros(100), [0.5]) == pytest.approx([0])


def test_gpd_recovers_parameters_and_tail_is_continuous():
    from scipy.stats import genpareto
    x = genpareto.rvs(0.3, scale=2, size=20000, random_state=0)
    xi, s = evt.fit_gpd(x)
    assert abs(xi - 0.3) < 0.04 and abs(s - 2) < 0.1
    d = evt.ResidualTail(np.random.default_rng(0).standard_t(3, 5000))
    v = np.linspace(-15, 15, 2001)
    assert (np.diff(d.sf(v)) <= 1e-9).all() and abs(d.sf(d.hi + 1e-9) - 0.05) < 1e-3
    assert abs(d.sf(d.upper_quantile(0.99)) - 0.01) < 1e-9


def test_declustering_and_extremal_index():
    x = np.zeros(1000)
    x[[10, 11, 12, 500]] = [5, 9, 6, 7]
    at, c, m = evt.decluster(x, 1, 24)
    assert m.tolist() == [9, 7] and len(at) == 4
    rng = np.random.default_rng(0)
    iid = rng.normal(size=20000)
    assert evt.extremal_index_intervals(iid, 2) > 0.9
    assert evt.extremal_index_intervals(np.maximum.reduce([np.roll(iid, k) for k in range(4)]), 2.5) < 0.4


def test_regime_probabilities_and_no_future():
    rng = np.random.default_rng(0)
    pn, ph = rng.random((400, 24)), rng.random((400, 24))
    pi = regime.probabilities(pn, ph)
    assert np.allclose(pi.sum(-1), 1) and pi.min() >= 0
    days, price = pd.date_range("2024-01-01", periods=400), rng.normal(80, 40, (400, 24))
    reg = np.where(price < 30, 0, np.where(price > 150, 2, 1)).astype(float)
    args = dict(scale=np.ones((400, 24)), pi=pi, inputs=rng.random((400, 24, 2)), days=days, first="2024-10-01", last="2024-12-31", train_from="2024-01-01")
    f0 = regime.forecasts(price, price * 0.9, regime=reg, **args)
    cut = days.get_loc(pd.Timestamp("2024-11-01"))
    p2, r2 = price.copy(), reg.copy()
    p2[cut:], r2[cut:] = 0, 1
    f1 = regime.forecasts(p2, price * 0.9, regime=r2, **args)
    for k in ("soft", "hard", "median"):
        assert np.array_equal(f0[k][:cut + 30], f1[k][:cut + 30], equal_nan=True)     # November uses errors up to 31 October
