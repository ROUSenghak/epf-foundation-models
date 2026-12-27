"""All 21 native quantiles of Chronos-2 (1% to 99%). The original study saved only 10% to 90%. Resumable, one file per year.

    python 16_chronos_tails.py A B
"""
import os
import sys
import time

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from chronos import Chronos2Pipeline                                         # noqa: E402

from epf import chronos_model                                                # noqa: E402
from extreme.features import TAIL_LEVELS                                     # noqa: E402
from extreme.paths import PRED                                               # noqa: E402
from extreme.setup import market                                             # noqa: E402

md, parts = market(), PRED / "parts"
pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", revision="915ec4364a8c2ad819c5cbfaf17fb092943969b0", device_map="cpu")
assert np.allclose(sorted(pipe.quantiles), TAIL_LEVELS), pipe.quantiles
for setting in sys.argv[1:]:
    full = np.full((len(md.days), 24, len(TAIL_LEVELS)), np.nan, np.float32)
    for year in range(2019, 2027):
        out, pos = parts / f"tails_{setting}_{year}.npy", md.positions(f"{year}-01-01", f"{year}-12-31")
        if not out.exists():
            t0, items = time.time(), chronos_model.build_inputs(md, pos)
            if setting == "A":
                for it in items:
                    it["future_covariates"] = {"load_fc": it["future_covariates"]["load_fc"]}
            q, _ = pipe.predict_quantiles(items, prediction_length=24, quantile_levels=TAIL_LEVELS, batch_size=48)
            np.save(out, np.sort(np.stack([x[0].float().numpy() for x in q]), -1))
            print(setting, year, f"{time.time() - t0:.0f} s", flush=True)
        full[pos] = np.load(out)
    np.save(PRED / f"chronos_tails_{setting}.npy", full)
