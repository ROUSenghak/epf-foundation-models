# Data audit

Checked on 27 December 2026. Publication times, market rules and sources: [INFORMATION_AVAILABILITY.md](INFORMATION_AVAILABILITY.md).

## What the data are

| Item | Finding |
|---|---|
| Source | SMARD (Bundesnetzagentur). Price: series 4169. Wind + solar day-ahead forecast: series 5097. Demand forecast: manual CSV export |
| Market | Day-ahead auction, Germany-Luxembourg, €/MWh; demand and wind + solar in MWh per hour |
| Period | 1 October 2018 – 26 December 2026: 3,008 days, 72,192 hours |
| Dataset version | `data/test_2026/DE_RECENT.csv`; its first 63,552 rows are identical to `data/DE_RECENT.csv`. A hash is written into every line of the experiment registry |
| Missing | One day, 31 January 2020: no demand forecast in the source, so the original pipeline dropped the whole day. "The 90 previous days" therefore spans 91 calendar days from February to April 2020 |
| Duplicates, NaN | None. Every day has exactly 24 rows |
| Clock changes | October: the double hour is averaged. March: the missing hour is interpolated. 17 days in total. One averaged or interpolated hour is negative; no conclusion depends on it (robustness check without clock-change days in 2026) |
| Implausible values | None found. The largest hourly jumps are ordinary Monday 05:00 ramps (demand) and evening solar ramps |
| Outliers | Kept. No price was removed, capped or smoothed |

## Verified claims of the original study

- 20 January 2025, 17:00: price 583.40 €/MWh; 50/50 mix 221 (Chronos-2 193, TabPFN-2 250). **Confirmed.**
- All published 2026 errors (naive, LEAR, DNN, Chronos-2, TabPFN-2, mix) are **reproduced** from the saved forecasts (automated test).
- Chronos-2 re-run on this machine with the frozen revision gives the saved 2025 forecasts to within 3e-5 €/MWh. **Reproducible.**
- "The wind + solar forecast is published at about 18:00, after the auction": **confirmed** by regulation 543/2013, Art. 14, and the SMARD manual.
- `src/epf/data.py` says in a docstring that both covariates are "available before the auction: safe to use for day D". For wind and solar this is **wrong** for the recent data; the README says so correctly.

## Problems that affect extremes

| Problem | Effect | What was done |
|---|---|---|
| **Wind + solar forecast for day D is not known at auction time** | Every model of the original study uses it | Results are split into setting B (with it) and settings A and W (without it) |
| **The spike of 26 June 2024 is not in the data.** After the coupling failure EPEX cleared at up to 2,325.83 €/MWh; SMARD shows the prices of the other exchanges (maximum 134.39) | The largest price of the period is absent. It was caused by a software fault, so no model could have learned it | Documented; not added by hand |
| **Hourly prices are averages of four quarter-hours since 1 October 2025** | Extremes are damped: 24 June 2026 was 665.82 as an hour, 747.10 as a quarter-hour. Counts before and after are not fully comparable | Documented. The rolling threshold adapts within 90 days |
| **Price floor.** 2 July 2023 reached the floor of −500; the floor moved to −600 on 29 May 2026 | The lower tail is cut off, so a tail model for negative prices is only valid above the floor | EVT for the lower tail is reported with this warning |
| **Vintages.** SMARD shows the latest value it holds. The demand forecast must be updated when it changes by 10% | Setting A may contain a few demand values revised after the auction | Cannot be checked: no public archive of vintages was found |
| **Price level.** Mean 89 €/MWh in 2025, 131 in 2026 | A fixed limit means something different every year | Rolling threshold as the primary definition |
| **Rules for negative prices** (support for new plants, 2021–2025) | Bidding at negative prices changed over the years | Documented; training windows tested |

## Forecast files

| Model | Years with out-of-sample forecasts | Quantiles | Setting |
|---|---|---|---|
| Naive, DNN | 2024–2026 | no | B |
| TabPFN-2 | 2024–2026 | 10–90% | B |
| LEAR | 2020–2023 (new), 2024–2026 | no | B |
| Chronos-2 | 2019–2023 (new), 2024–2026 | 10–90% | B |
| LEAR, Chronos-2, strict | 2020–2026, 2019–2026 (new) | Chronos-2 only | A |
| Chronos-2 with weather | May 2024 – 2026 (new) | yes | W |

All are genuine forecasts: each value for day D uses prices up to D-1 only. No quantile beyond 10% and 90% was saved, so any
statement about rarer levels needs a tail model.

## Archived weather (setting W)

Open-Meteo Previous Runs API, models `icon_global` and `gfs_global`, 14 points in Germany and its seas, 100 m wind, sunshine
and temperature with the suffix `_previous_day2` (run started at least 48 hours before each hour, so public before noon on D-1).
First complete day: 20 February 2024. Licence CC BY 4.0, free for non-commercial use.

## Not used

`data/fuel_daily.csv` (gas, coal, CO₂): its source is not documented in the repository and it ends in 2025. Outages: usable only with
message time stamps, which were not collected.
