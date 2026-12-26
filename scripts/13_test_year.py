"""The final test, following TEST_PLAN_2026.md. Run 12_build_test_year.py and the TabPFN-2 notebook first.

    export PYTHONPATH=src EPF_DATA=data/test_2026
    python scripts/11_lear_4windows.py 2026
    python scripts/11_lear_4windows.py 2026 --daily
    python scripts/09_dnn.py forecast 2026
    python scripts/13_test_year.py forecast 2026      # naive and Chronos-2
    python scripts/13_test_year.py score 2026         # once
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd

from epf import baselines, config, data, forecasts, metrics
from epf.experiments import battery_backtest

warnings.filterwarnings("ignore")
CHRONOS_REVISION = "915ec4364a8c2ad819c5cbfaf17fb092943969b0"
COMPARISONS = [("mix", "lear"), ("tabpfn2", "lear"), ("chronos2", "lear"), ("mix", "tabpfn2"), ("tabpfn2", "chronos2"),
               ("mix", "lear_daily")]          # extra check, added before any 2026 score (see the plan's notes)

command, year = sys.argv[1], int(sys.argv[2])
config.use_market("DE_RECENT")
D = config.FORECAST_DIR.parent / "second_year"
OUT = config.FORECAST_DIR.parent / f"final_test_{year}"
MD = data.load_market()
POS = MD.positions(f"{year}-01-01", f"{year}-12-31")


def forecast():
    import torch
    from chronos import Chronos2Pipeline
    from epf import chronos_model

    forecasts.make_frame(MD, POS, baselines.naive_forecast(MD, POS), "naive").to_parquet(D / f"naive_{year}.parquet", index=False)
    pipe = Chronos2Pipeline.from_pretrained(config.CHRONOS_MODEL_ID, revision=CHRONOS_REVISION,
                                            device_map="cuda" if torch.cuda.is_available() else "cpu")
    p, q = chronos_model.predict(pipe, MD, POS)
    forecasts.make_frame(MD, POS, p, "chronos2_zs_covariates", q).to_parquet(D / f"chronos2_zs_covariates_{year}.parquet", index=False)
    print(f"{year}: naive and Chronos-2 forecasts saved, {len(POS)} days")


def gain_interval(g, B=4000):
    rng = np.random.default_rng(config.SEED)
    n = len(g)
    means = [np.concatenate([g[i:i + 7] for i in rng.integers(0, n - 6, n // 7 + 1)])[:n].mean() for _ in range(B)]
    return np.percentile(means, [2.5, 97.5])


def score():
    if (OUT / "scores.csv").exists():
        raise SystemExit(f"Already scored: see {OUT}. The plan allows one run.")
    left_out = pd.to_datetime(json.loads((config.DATA_DIR / "missing_days.json").read_text()))
    pos = POS[~MD.days[POS].isin(left_out)]
    truth, days = MD.price[pos], MD.days[pos]
    files = {"tabpfn2": "tabpfn2", "chronos2": "chronos2_zs_covariates", "lear": "lear_4windows", "lear_daily": "lear_4windows_daily", "dnn": "dnn", "naive": "naive"}
    P, Q = {}, {}
    for name, file in files.items():
        f = pd.read_parquet(D / f"{file}_{year}.parquet").sort_values(["day", "hour"])
        f = f[f.day.isin(days)]
        assert len(f) == truth.size and not f.duplicated(["day", "hour"]).any() and f.point.notna().all(), name
        assert np.allclose(f.actual.to_numpy(), truth.ravel()), f"{name}: different prices"
        P[name] = f.point.to_numpy().reshape(truth.shape)
        if f[config.QCOLS].notna().all().all():
            Q[name] = f[config.QCOLS].to_numpy().reshape(*truth.shape, -1)
    P = {"mix": (P["chronos2"] + P["tabpfn2"]) / 2, **P}
    Q = {"mix": (Q["chronos2"] + Q["tabpfn2"]) / 2, **Q}

    long = pd.concat([forecasts.make_frame(MD, pos, p, n, Q.get(n)) for n, p in P.items()])
    day = pd.DataFrame({n: np.abs(p - truth).mean(1) for n, p in P.items()}, index=days)
    month = day.groupby(day.index.month).mean()
    top = truth >= np.quantile(truth, 0.95)
    t = pd.DataFrame({"MAE": day.mean(),
                      "MAE top 5% prices": {n: np.abs(p - truth)[top].mean() for n, p in P.items()},
                      "MAE negative prices": {n: np.abs(p - truth)[truth < 0].mean() for n, p in P.items()},
                      "battery %": 100 * battery_backtest(long).set_index("model")["capture_rate"],
                      "pinball": {n: metrics.pinball(truth.ravel(), q.reshape(-1, q.shape[-1])).mean() for n, q in Q.items()},
                      "80% range hit": {n: 100 * ((truth >= q[..., 0]) & (truth <= q[..., -1])).mean() for n, q in Q.items()},
                      }).loc[list(P)].round(2)
    rows = []
    for a, b in COMPARISONS:
        g = (day[b] - day[a]).to_numpy()
        low, high = gain_interval(g)
        p = metrics.dm_test(long, b, a)
        rows.append({"comparison": f"{a} beats {b}", "gain": round(g.mean(), 2), "gain %": round(100 * g.mean() / day[b].mean(), 1),
                     "95% low": round(low, 2), "95% high": round(high, 2), "DM p": round(p, 4),
                     "months won": f"{(month[a] < month[b]).sum()}/{len(month)}",
                     "result": "yes" if g.mean() > 0 and p < 0.05 and low > 0 else "no clear difference"})
    c = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "scores.csv")
    c.to_csv(OUT / "comparisons.csv", index=False)
    print(f"{year}: {len(days)} days, {days[0].date()} to {days[-1].date()}, left out: {len(left_out)}\n\n{t.to_string()}\n\n{c.to_string(index=False)}")


{"forecast": forecast, "score": score}[command]()
