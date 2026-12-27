"""Known answers for thresholds, labels, episodes, metrics and inference."""
import numpy as np
import pandas as pd
import pytest

from extreme import evaluate as ev
from extreme import events, stats

DAYS = pd.date_range("2024-01-01", periods=6)


def test_threshold_uses_only_earlier_days():
    p = np.random.default_rng(0).normal(50, 10, (120, 24))
    u = events.rolling_threshold(p, 90, 0.99)
    assert np.isnan(u[:90]).all() and u[95] == np.quantile(p[5:95], 0.99)
    q = p.copy()
    q[100:] += 500
    assert np.array_equal(events.rolling_threshold(q, 90, 0.99)[:101], u[:101], equal_nan=True)


def test_labels_and_warmup():
    p = np.array([[1.0, 5.0], [3.0, -1.0]])
    assert np.isnan(events.label_high(p, [np.nan, 2])[0]).all()
    assert events.label_high(p, 2).tolist() == [[0, 1], [1, 0]]
    assert events.label_low(p, 0).tolist() == [[0, 0], [0, 1]]


def test_episode_crosses_midnight_and_gap_rule():
    y = np.zeros((6, 24))
    y[0, 23] = y[1, 0] = y[1, 2] = y[3, 5] = 1
    p = np.where(y == 1, 300.0, 50.0)
    e = events.episodes(y, p, DAYS, 200)
    assert e.hours.tolist() == [2, 1, 1] and e.severity.tolist() == [200, 100, 100]
    assert e.start[0] == pd.Timestamp("2024-01-01 23:00") and e.end[0] == pd.Timestamp("2024-01-02 00:00")
    g = events.episodes(y, p, DAYS, 200, max_gap=1)
    assert g.hours.tolist() == [3, 1] and g.span.tolist() == [4, 1]


def test_no_events():
    y = np.zeros((6, 24))
    assert len(events.episodes(y, y, DAYS)) == 0
    assert np.isnan(ev.ap(y.ravel(), y.ravel())) and np.isnan(ev.recall_at_budget(y.ravel(), y.ravel(), 10, 6)[0])
    assert ev.confusion(y, y)["TN"] == 144


def test_jump_label_compares_with_previous_evening():
    p = np.full((100, 24), 50.0) + np.random.default_rng(0).normal(0, 1, (100, 24))
    p[95, 0] = 500
    y = events.label_jump(p, 90, 0.99)
    assert y[95, 0] == 1 and events.label_jump(p, 90, 0.99, up=False)[95, 1] == 1


def test_regimes_exclusive_and_exhaustive():
    r = events.regimes(np.array([[-1.0, 0.0, 5.0, 11.0]]), np.array([10.0]))
    assert r.tolist() == [[0, 1, 1, 2]]
    with pytest.raises(ValueError):
        events.regimes(np.zeros((1, 2)), np.array([-5.0]))


def test_average_precision_known_value():
    assert ev.ap([1, 0, 1, 0], [4, 3, 2, 1]) == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)


def test_recall_at_budget():
    y, s = np.array([1, 0, 1, 0, 1, 0]), np.array([6, 5, 4, 3, 2, 1.0])
    assert ev.recall_at_budget(y, s, 1, 30)[0] == pytest.approx(2 / 3)
    assert ev.recall_at_budget(y, s, 0, 30)[0] == pytest.approx(1 / 3)
    assert ev.recall_at_budget(y, np.ones(6), 1, 30)[0] == 0        # ties cannot be split


def test_confusion_and_probability_scores():
    c = ev.confusion([1, 1, 0, 0], [1, 0, 1, 0])
    assert (c["TP"], c["FP"], c["FN"], c["TN"]) == (1, 1, 1, 1) and c["F1"] == 0.5 and c["MCC"] == 0
    assert ev.brier(np.array([1, 0]), np.array([0.5, 0.5])) == 0.25
    assert ev.log_loss(np.array([1, 0]), np.array([0.5, 0.5])) == pytest.approx(np.log(2))


def test_calibration_line_recovers_truth():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.02, 0.6, 40000)
    slope, icpt = ev.calibration_line((rng.random(40000) < p).astype(int), p)
    assert abs(slope - 1) < 0.05 and abs(icpt) < 0.07


def test_interval_score():
    assert ev.interval_score(np.array([5.0, 12.0]), 0.0, 10.0).tolist() == [10, 30]


def test_bootstrap_and_dm():
    rng = np.random.default_rng(0)
    y = (rng.random((200, 24)) < 0.05).astype(int)
    good, bad = y + rng.normal(0, 0.3, y.shape), rng.normal(0, 1, y.shape)
    r = stats.paired_bootstrap(ev.ap, y, good, bad, B=100)
    assert r["low"] > 0 and r["low"] < r["diff"] < r["high"] + 0.05
    same = stats.paired_bootstrap(ev.ap, y, good, good, B=50)
    assert same["diff"] == 0 and same["p"] == 1
    a, b = rng.normal(2, 1, 300), rng.normal(1, 1, 300)
    assert stats.dm_hac(a, b)["p"] < 0.001 and stats.dm_hac(a, a)["p"] == 1
    assert stats.holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])


def test_blocks_keep_neighbours_together():
    i = stats.block_days(100, 7, 20)
    assert i.shape == (20, 100) and (np.diff(i[:, :7]) % 100 == 1).all()


def test_brier_parts_add_up_and_isotonic_uses_the_past():
    from extreme import models
    rng = np.random.default_rng(0)
    p = rng.random(5000)
    y = (rng.random(5000) < p ** 2).astype(int)
    b = ev.brier_parts(y, p)
    assert b["miscalibration"] - b["discrimination"] + b["uncertainty"] == pytest.approx(ev.brier(y, p)) and b["miscalibration"] > 0.02
    days = pd.date_range("2024-01-01", periods=200)
    s = rng.normal(size=(200, 24))
    t = (s + rng.normal(size=s.shape) > 1.5).astype(float)
    a = models.isotonic_probability(s, t, days, "2024-04-01", "2024-06-30", "2024-01-01")
    t2 = t.copy()
    t2[121:] = 1                                                             # from 1 May on
    c = models.isotonic_probability(s, t2, days, "2024-04-01", "2024-06-30", "2024-01-01")
    assert np.array_equal(a[91:152], c[91:152]) and not np.array_equal(a[152:182], c[152:182])


def test_dm_variance_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(3)
    d = np.convolve(rng.normal(0.2, 1, 305), np.ones(5) / 5, "valid")
    r = stats.dm_hac(d, np.zeros_like(d))
    fit = sm.OLS(d, np.ones_like(d)).fit(cov_type="HAC", cov_kwds={"maxlags": r["lag"], "use_correction": False})
    assert r["stat"] == pytest.approx(fit.tvalues[0], rel=1e-6)
