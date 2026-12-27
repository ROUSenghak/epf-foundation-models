"""Extra out-of-sample base forecasts, all on CPU, resumable (one parquet per model and year, then joined).

  chronos_B, lear_B : same information as the original study, for the years before 2024
  chronos_A, lear_A : strict pre-auction information (no wind + solar forecast for the delivery day), 2019/20-2026

    PYTHONPATH=src:research/extreme_prices/src .venv/bin/python research/extreme_prices/scripts/01_base_forecasts.py
"""
import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from epf import chronos_model, forecasts                                     # noqa: E402
from extreme.data import load_market, strict_market                          # noqa: E402
from extreme.paths import PRED, REPO                                         # noqa: E402

REVISION = "915ec4364a8c2ad819c5cbfaf17fb092943969b0"                        # the frozen revision of the original study
md, md_a = load_market(), strict_market(load_market())
parts = PRED / "parts"
parts.mkdir(parents=True, exist_ok=True)


def lear():
    spec = importlib.util.spec_from_file_location("lear4", REPO / "scripts" / "11_lear_4windows.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.forecast


def chronos_predict(pipe, pos, setting):
    items = chronos_model.build_inputs(md, pos)
    if setting == "A":                              # history of the wind + solar forecast stays, day D is removed
        for it in items:
            it["future_covariates"] = {"load_fc": it["future_covariates"]["load_fc"]}
    q, m = pipe.predict_quantiles(items, prediction_length=24, quantile_levels=forecasts.config.QUANTILES, batch_size=48)
    return np.stack([x[0].float().numpy() for x in m]), np.stack([x[0].float().numpy() for x in q])


jobs = [("chronos_B", y) for y in range(2019, 2024)] + [("chronos_A", y) for y in range(2019, 2027)] \
     + [("lear_B", y) for y in range(2020, 2024)] + [("lear_A", y) for y in range(2020, 2027)]
only = sys.argv[1:]                                 # e.g. "lear_B" or "lear_B:2023": several workers can share the jobs
pipe = None
for name, year in jobs:
    if only and name not in only and f"{name}:{year}" not in only:
        continue
    out = parts / f"{name}_{year}.parquet"
    if out.exists():
        continue
    t0, (kind, setting) = time.time(), name.split("_")
    pos = md.positions(f"{year}-01-01", f"{year}-12-31")
    if kind == "chronos":
        if pipe is None:
            from chronos import Chronos2Pipeline
            pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", revision=REVISION, device_map="cpu")
        p, q = chronos_predict(pipe, pos, setting)
    else:
        pipe = None
        p, q = lear()(md if setting == "B" else md_a, pos), None
    forecasts.make_frame(md, pos, p, name, q).to_parquet(out, index=False)
    print(f"{name} {year}: {len(pos)} days, {time.time() - t0:.0f} s", flush=True)

for name in dict(jobs):
    files = sorted(parts.glob(f"{name}_*.parquet"))
    if len(files) < sum(n == name for n, _ in jobs):
        continue                                    # another worker is not done yet; the last one joins
    pd.concat([pd.read_parquet(f) for f in files]).to_parquet(PRED / f"{name}.parquet", index=False)
print("done", only or "all")
