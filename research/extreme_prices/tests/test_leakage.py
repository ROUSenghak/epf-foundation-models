"""Changing the future must never change a feature, a threshold or a prediction of an earlier day."""
import numpy as np
import pandas as pd
import pytest

from epf.data import MarketData
from extreme import events, features, models
from extreme.data import strict_market


def base_models(md, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for k in ("chronos", "lear"):
        p = md.price + rng.normal(0, 5, md.price.shape)
        out[k] = (p, np.sort(p[..., None] + np.linspace(-10, 10, 9), axis=-1) if k == "chronos" else None)
    return out


def table(md, base, setting, proxy=None):
    u = events.rolling_threshold(md.price)
    y = events.label_high(md.price, u)
    return features.build(md, u, y, base, setting, res_proxy=proxy), y


@pytest.mark.parametrize("setting", ["A", "B", "W"])
def test_features_ignore_the_future(toy, setting):
    base, d = base_models(toy), 200
    proxy = toy.covariates["res_fc"] * 1.1
    t0, _ = table(toy, base, setting, proxy)
    P, cov = toy.price.copy(), {k: v.copy() for k, v in toy.covariates.items()}
    P[d:] = 999                                                         # prices of day D and later
    first_hidden = d if setting in "AW" else d + 1                      # wind + solar forecast of day D: hidden in A and W
    cov["res_fc"][first_hidden:] = 1
    cov["load_fc"][d + 1:] = 1
    changed = MarketData(toy.market, toy.days, P, cov)
    b2 = {k: (p.copy(), None if q is None else q.copy()) for k, (p, q) in base.items()}
    for p, q in b2.values():
        p[d + 1:] = 0
        if q is not None:
            q[d + 1:] = 0
    t1, _ = table(changed, b2, setting, np.where(np.arange(len(P))[:, None] > d, 0, proxy))
    pd.testing.assert_frame_equal(t0.x.iloc[: 24 * (d + 1)], t1.x.iloc[: 24 * (d + 1)])


def test_setting_a_does_not_contain_day_d_renewables(toy):
    """Changing only the wind + solar forecast of day D changes setting B, but not setting A."""
    base, d = base_models(toy), 200
    cov = {k: v.copy() for k, v in toy.covariates.items()}
    cov["res_fc"][d] *= 1.5
    changed = MarketData(toy.market, toy.days, toy.price, cov)
    rows = slice(24 * d, 24 * (d + 1))
    same = lambda s: table(toy, base, s)[0].x.iloc[rows].equals(table(changed, base, s)[0].x.iloc[rows])
    assert same("A") and not same("B")


def test_strict_market_shifts_by_one_day(toy):
    a = strict_market(toy)
    assert np.array_equal(a.covariates["res_fc_lag1"][10], toy.covariates["res_fc"][9])
    assert np.array_equal(a.covariates["load_fc"], toy.covariates["load_fc"])


@pytest.mark.parametrize("kind", ["logit_l2", "lgbm"])
def test_predictions_ignore_the_future_and_repeat(toy, kind):
    t, y = table(toy, base_models(toy), "B")
    y = np.where(np.isnan(y), np.nan, (toy.price > np.quantile(toy.price, 0.95)).astype(float))
    args = dict(days=toy.days, first="2015-10-01", last="2015-12-31", train_from="2015-05-01", kind=kind)
    p0 = models.walk_forward(t.x, y, **args)
    y2, x2 = y.copy(), t.x.copy()
    cut = toy.pos("2015-11-01")
    y2[cut:] = 1 - y2[cut:]
    p1 = models.walk_forward(x2, y2, **args)
    oct_, nov = slice(toy.pos("2015-10-01"), cut), slice(cut, cut + 30)
    assert np.array_equal(p0[oct_], p1[oct_])
    assert np.array_equal(p0[nov], p1[nov])                             # November is fitted on data up to 31 October
    assert np.array_equal(p0, models.walk_forward(t.x, y, **args), equal_nan=True)
    v = p0[np.isfinite(p0)]
    assert ((v >= 0) & (v <= 1)).all() and np.isfinite(p0[oct_]).all()


def test_too_few_events_gives_past_frequency(toy):
    t, y = table(toy, base_models(toy), "B")
    y = np.zeros_like(y)
    p = models.walk_forward(t.x, y, toy.days, "2015-10-01", "2015-10-31", "2015-05-01")
    assert (p[np.isfinite(p)] == 0).all()


def test_recalibration_uses_the_past_only(toy):
    rng = np.random.default_rng(0)
    y = (rng.random(toy.price.shape) < 0.1).astype(float)
    p = np.clip(0.3 * y + rng.random(y.shape) * 0.5, 0.01, 0.99)
    c0 = models.recalibrate(p, y, toy.days, "2015-08-01", "2015-12-31")
    y[toy.pos("2015-10-01"):] = 1
    c1 = models.recalibrate(p, y, toy.days, "2015-08-01", "2015-12-31")
    e = toy.pos("2015-11-01")
    assert np.isnan(c0[:toy.pos("2015-08-01")]).all() and np.array_equal(c0[:e], c1[:e], equal_nan=True) and not np.array_equal(c0[e:], c1[e:])


def test_month_blocks_are_chronological_and_complete(toy):
    b = models.month_starts(toy.days, "2015-10-01", "2016-02-08")
    assert len(b) == 5 and all(x[1] == y[0] for x, y in zip(b, b[1:]))


def test_exceed_probability_known_values():
    lev = np.array(features.TAIL_LEVELS)
    q = np.tile(np.linspace(0, 100, 21), (1, 24, 1))
    f = lambda u: features.exceed_probability(q, np.array([float(u)]))[0, 0]
    assert f(50) == pytest.approx(0.5) and f(100) == pytest.approx(0.01, abs=1e-6) and f(5) == pytest.approx(0.95)
    assert 0 < f(300) < f(150) < 0.01 and f(-50) > 0.99
    assert len(lev) == 21 and (np.diff([f(u) for u in range(-50, 200, 3)]) <= 1e-9).all()
