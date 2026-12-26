"""Checks on tiny examples where the right answer is known. Run: pytest -q"""

import http.server
import json
import threading
import io

import numpy as np
import pandas as pd
import pytest

from epf import baselines, config, data, experiments, forecasts, metrics, smard


# ---------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def md():
    return data.to_market_data(data.make_synthetic("2015-01-05", "2015-03-29"), "DE_SYNTH")


# ---------------------------------------------------------------- data


def test_shapes(md):
    assert md.price.shape == (len(md.days), 24)
    assert set(md.covariates) == {"load_fc", "res_fc"}


def test_make_synthetic_shape():
    raw = data.make_synthetic("2016-01-04", "2016-01-10")
    assert len(raw) == 7 * 24
    assert list(raw.columns) == ["price", "load_fc", "res_fc"]


def test_de_recent_in_columns():
    assert "DE_RECENT" in data.COLUMNS
    assert data.COLUMNS["DE_RECENT"] == ["price", "load_fc", "res_fc"]


# ---------------------------------------------------------------- config


def test_use_market_de():
    config.use_market("DE")
    assert config.MARKET == "DE"
    assert config.TRAIN_END == "2015-12-31"
    assert config.TEST_START == "2017-01-01"
    assert config.TEST_END == "2017-12-31"
    assert config.FINAL_TRAIN_END == "2016-12-31"


def test_use_market_de_recent():
    config.use_market("DE_RECENT")
    assert config.MARKET == "DE_RECENT"
    assert config.TRAIN_END == "2023-12-31"
    assert config.VAL_START == "2024-01-01"
    assert config.TEST_START == "2025-01-01"
    assert config.FINAL_TRAIN_END == "2024-12-31"
    config.use_market("DE")  # restore


# ---------------------------------------------------------------- baselines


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


def test_lear_runs_and_produces_24_columns():
    # LassoLarsIC needs more days than features (247 for DE): use a longer series than the shared fixture
    md = data.to_market_data(data.make_synthetic("2014-01-06", "2015-03-29"), "DE_SYNTH")
    pos = md.positions("2015-03-15", "2015-03-21")
    pred = baselines.lear_forecast(md, pos, calibration_days=364, recalibrate_every=7, verbose=False)
    assert pred.shape == (len(pos), 24)
    assert np.isfinite(pred).all()


def test_scaler_roundtrip():
    x = np.random.default_rng(0).normal(50, 30, (200, 5))
    s = baselines.MedianAsinhScaler().fit(x)
    np.testing.assert_allclose(s.inverse_transform(s.transform(x)), x, atol=1e-8)


# ---------------------------------------------------------------- forecasts


def test_forecast_frame_shape(md):
    pos = md.positions("2015-03-01", "2015-03-03")
    q = np.random.default_rng(0).normal(50, 5, (len(pos), 24, len(config.QUANTILES)))
    fc = forecasts.make_frame(md, pos, md.price[pos], "test_model", q)
    assert len(fc) == len(pos) * 24
    assert "point" in fc.columns
    assert all(c in fc.columns for c in config.QCOLS)
    assert "actual" in fc.columns


# ---------------------------------------------------------------- metrics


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


def test_coverage_known_values():
    y = np.array([5.0, 10.0, 15.0, 20.0, 25.0])
    q = np.array([[4, 6], [8, 12], [14, 16], [22, 28], [20, 30]])
    # Rows: 5 in [4,6]->yes, 10 in [8,12]->yes, 15 in [14,16]->yes, 20 in [22,28]->no, 25 in [20,30]->yes
    fc = pd.DataFrame({"actual": y, "point": y, "q0.1": q[:, 0], "q0.9": q[:, 1]})
    for c in config.QCOLS:
        if c not in fc.columns:
            fc[c] = np.nan
    fc["q0.1"] = q[:, 0]
    fc["q0.9"] = q[:, 1]
    s = metrics.score(fc)
    assert s["coverage80"] == pytest.approx(0.8)


def test_dm_detects_better_model(md):
    pos = md.positions("2015-01-20", "2015-03-29")
    rng = np.random.default_rng(1)
    good = forecasts.make_frame(md, pos, md.price[pos] + rng.normal(0, 1, (len(pos), 24)), "good")
    bad = forecasts.make_frame(md, pos, md.price[pos] + rng.normal(0, 10, (len(pos), 24)), "bad")
    fc = pd.concat([good, bad])
    assert metrics.dm_test(fc, "bad", "good") < 0.01
    assert metrics.dm_test(fc, "good", "bad") > 0.99


# ---------------------------------------------------------------- experiments


def test_battery_perfect_foresight_captures_everything(md):
    pos = md.positions("2015-03-01", "2015-03-29")
    fc = forecasts.make_frame(md, pos, md.price[pos], "perfect")
    out = experiments.battery_backtest(fc)
    assert out["capture_rate"].iloc[0] == pytest.approx(1.0)


def test_merit_order_response_sign(md):
    pos = md.positions("2015-02-01", "2015-02-28")

    def predict_fn(scale):
        factor = scale.get("res_fc", 1.0)
        return md.price[pos] - factor * 2  # simulates: more renewables -> lower price

    r = experiments.merit_order_response(predict_fn, md, pos, factors=(0.8, 1.0, 1.2))
    avg = r.groupby("factor")["delta"].mean()
    assert avg[0.8] > 0  # less renewables -> higher price
    assert avg[1.2] < 0  # more renewables -> lower price


# ---------------------------------------------------------------- SMARD


def test_smard_clock_change_october_25h():
    """25-hour day (October DST): duplicate hour is averaged to give 24 rows."""
    # Simulate: Oct 27 2024 has 25 hours in Berlin (clocks go back at 3 AM)
    utc_idx = pd.date_range("2024-10-27", periods=25, freq="h", tz="UTC")
    values = np.arange(25, dtype=float)
    s = pd.Series(values, index=utc_idx)
    result = smard.to_local_24h(s, "2024-10-27", "2024-10-27")
    assert len(result) == 24


def test_smard_clock_change_march_23h():
    """23-hour day (March DST): missing hour is interpolated to give 24 rows."""
    utc_idx = pd.date_range("2025-03-30", periods=23, freq="h", tz="UTC")
    values = np.arange(23, dtype=float)
    s = pd.Series(values, index=utc_idx)
    result = smard.to_local_24h(s, "2025-03-30", "2025-03-30")
    assert len(result) == 24
    assert np.isfinite(result.values).all()


def test_smard_csv_german_format(tmp_path):
    """Parse a German-format SMARD CSV (semicolons, comma decimals)."""
    csv_content = (
        "Datum;Anfang;Ende;Prognostizierter Stromverbrauch [MWh]\n"
        "01.02.2024;00:00;01:00;52123,45\n"
        "01.02.2024;01:00;02:00;51234,56\n"
        "01.02.2024;02:00;03:00;50345,67\n"
    )
    csv_path = tmp_path / "load.csv"
    csv_path.write_text(csv_content, encoding="utf-8-sig")
    s = smard.load_csv_load_forecast(tmp_path)
    assert len(s) == 3
    assert s.iloc[0] == pytest.approx(52123.45)


def test_smard_csv_german_datum_von_format(tmp_path):
    (tmp_path / "load.csv").write_text(
        "Datum von;Datum bis;Netzlast [MWh] Berechnete Auflösungen;Residuallast [MWh] Berechnete Auflösungen\n"
        "01.02.2026 00:00;01.02.2026 01:00;46.296,66;8.905,06\n"
        "01.02.2026 01:00;01.02.2026 02:00;44.378,29;5.557,88\n", encoding="utf-8-sig")
    s = smard.load_csv_load_forecast(tmp_path)
    assert s.tolist() == [46296.66, 44378.29]
    assert s.index[0] == pd.Timestamp("2026-01-31 23:00", tz="UTC")


def test_smard_csv_english_format(tmp_path):
    """Parse an English-format SMARD CSV (semicolons, dot decimals, Start date column)."""
    csv_content = (
        "Start date;End date;grid load [MWh] Calculated resolutions;Residual load [MWh]\n"
        "Feb 1, 2024 12:00 AM;Feb 1, 2024 1:00 AM;52,123.45;40,000.00\n"
        "Feb 1, 2024 1:00 AM;Feb 1, 2024 2:00 AM;51,234.56;39,000.00\n"
        "Feb 1, 2024 2:00 AM;Feb 1, 2024 3:00 AM;50,345.67;38,000.00\n"
    )
    csv_path = tmp_path / "load_en.csv"
    csv_path.write_text(csv_content, encoding="utf-8-sig")
    s = smard.load_csv_load_forecast(tmp_path)
    assert len(s) == 3
    assert s.iloc[0] == pytest.approx(52123.45)


class _FakeSMARDHandler(http.server.BaseHTTPRequestHandler):
    """Minimal fake SMARD server for testing fetch_series."""

    def do_GET(self):
        if "index_" in self.path:
            body = json.dumps({"timestamps": [1696118400000]}).encode()
        else:
            body = json.dumps({
                "series": [
                    [1696118400000, 50.0],
                    [1696122000000, 51.0],
                    [1696125600000, 52.0],
                ]
            }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass  # silence server logs during tests


def test_smard_server_download():
    """End-to-end: fetch_series against a fake SMARD HTTP server."""
    server = http.server.HTTPServer(("127.0.0.1", 0), _FakeSMARDHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.handle_request, daemon=True)
    t.start()
    # Second request for the data endpoint
    t2 = threading.Thread(target=server.handle_request, daemon=True)
    t2.start()

    base = f"http://127.0.0.1:{port}"
    s = smard.fetch_series(4169, "2023-10-01", "2023-10-07", base_url=base)
    assert len(s) >= 1
    assert s.iloc[0] == pytest.approx(50.0)
    server.server_close()
