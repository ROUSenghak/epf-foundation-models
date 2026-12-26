"""Build the data for the final test year: everything up to the year before, unchanged, plus the new year from SMARD.

    PYTHONPATH=src python scripts/12_build_test_year.py 2026 <SMARD "Forecasted consumption" CSV>

Writes data/test_<year>/DE_RECENT.csv. Days with missing source values are filled so the models can run, and listed
in missing_days.json so the scoring leaves them out (TEST_PLAN_2026.md). Prints no prices.
"""
import json
import shutil
import sys

import pandas as pd

from epf import config, smard

year, csv = int(sys.argv[1]), sys.argv[2]
out = config.DATA_DIR / f"test_{year}"
load_dir = out / "load_forecast"
load_dir.mkdir(parents=True, exist_ok=True)
for old in load_dir.glob("*.csv"):
    old.unlink()
shutil.copy(csv, load_dir)

first, last = f"{year}-01-01", f"{year}-12-31"
raw = {n: smard.fetch_series(f, f"{year - 1}-12-31", last) for n, f in smard.FILTERS.items()}   # no cache: always fresh
raw["load_fc"] = smard.load_csv_load_forecast(load_dir)

hours = pd.date_range(first, f"{year + 1}-01-01", freq="h", tz=smard.TZ, inclusive="left")
source = pd.DataFrame({n: s.tz_convert(smard.TZ).reindex(hours) for n, s in raw.items()})[["price", "load_fc", "res_fc"]]
gaps = source.isna().any(axis=1).groupby(hours.tz_localize(None).normalize()).any()
end = gaps[~gaps].index.max()                       # the last complete day
missing = [str(d.date()) for d in gaps[gaps].index if d < end]
new = pd.DataFrame({c: smard.to_local_24h(source[c].interpolate(), first, str(end.date())) for c in source})
new.index.name = "timestamp"

past = pd.read_csv(config.DATA_DIR / "DE_RECENT.csv", index_col=0, parse_dates=True)
full = pd.concat([past[past.index < first], new])
assert new.index.equals(pd.date_range(first, end + pd.Timedelta(hours=23), freq="h")) and full.index.is_unique
assert not full.isna().any().any()
full.to_csv(out / "DE_RECENT.csv")
(out / "missing_days.json").write_text(json.dumps(missing))
print(f"{year}: {len(new) // 24} days, up to {end.date()}. Days with missing values, left out of the scores: {missing or 'none'}")
