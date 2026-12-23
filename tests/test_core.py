"""Checks on tiny examples where the right answer is known. Run: pytest -q"""

import numpy as np
import pandas as pd
import pytest

from epf import baselines, config, data, experiments, forecasts, metrics


@pytest.fixture(scope="module")
def md():
    return data.to_market_data(data.make_synthetic("2015-01-05", "2015-03-29"), "DE_SYNTH")


def test_shapes(md):
    assert md.price.shape == (len(md.days), 24)
    assert set(md.covariates) == {"load_fc", "res_fc"}


def test_naive_rule(md):
    pos = md.positions("2015-02-02", "2015-02-08")  # Monday -> Sunday
    pred = baselines.naive_forecast(md, pos)
    for i, t in enumerate(pos):
        lag = 7 if md.days[t].dayofweek in (0, 5, 6) else 1
        np.testing.assert_array_equal(pred[i], md.price[t - lag])


def test_lear_features_use_no_future_prices(md):
    """Changing day D's price must not change the features for day D (no look-ahead)."""
    t = np.array([md.pos("2015-03-02")])
    before, _ = baselines.lear_features(md, t)
    md.price[t[0]] += 1000
    after, _ = baselines.lear_features(md, t)
    md.price[t[0]] -= 1000
    np.testing.assert_array_equal(before, after)


def test_scaler_roundtrip():
    x = np.random.default_rng(0).normal(50, 30, (200, 5))
    s = baselines.MedianAsinhScaler().fit(x)
    np.testing.assert_allclose(s.inverse_transform(s.transform(x)), x, atol=1e-8)


def test_pinball_known_values():
    y = np.array([10.0])
    q = np.array([[8.0, 10.0, 13.0]])
    # tau=0.1: under-forecast by 2 -> 0.1*2 ; tau=0.5: exact -> 0 ; tau=0.9: over by 3 -> 0.1*3
    np.testing.assert_allclose(metrics.pinball(y, q, [0.1, 0.5, 0.9]), [0.2, 0.0, 0.3])


def test_perfect_forecast_scores_zero(md):
    pos = md.positions("2015-03-01", "2015-03-07")
    q = np.repeat(md.price[pos][..., None], len(config.QUANTILES), axis=-1)
    fc = forecasts.make_frame(md, pos, md.price[pos], "perfect", q)
    s = metrics.score(fc)
    assert s["MAE"] == 0 and s["CRPS"] == 0 and s["coverage80"] == 1


def test_dm_detects_better_model(md):
    pos = md.positions("2015-01-20", "2015-03-29")
    rng = np.random.default_rng(1)
    good = forecasts.make_frame(md, pos, md.price[pos] + rng.normal(0, 1, (len(pos), 24)), "good")
    bad = forecasts.make_frame(md, pos, md.price[pos] + rng.normal(0, 10, (len(pos), 24)), "bad")
    fc = pd.concat([good, bad])
    assert metrics.dm_test(fc, "bad", "good") < 0.01
    assert metrics.dm_test(fc, "good", "bad") > 0.99


def test_battery_perfect_foresight_captures_everything(md):
    pos = md.positions("2015-03-01", "2015-03-29")
    fc = forecasts.make_frame(md, pos, md.price[pos], "perfect")
    out = experiments.battery_backtest(fc)
    assert out["capture_rate"].iloc[0] == pytest.approx(1.0)
