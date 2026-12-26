# Final test on 2026: rules written before seeing any result

Written on 26 December 2026. At this point no 2026 electricity price has been downloaded or used in this project: the
data ends on 31 December 2025. The date of the commit that adds this file is the proof.

**Question:** do pretrained models that were never trained on German prices beat the standard electricity price models
on a year that played no part in any decision?

## Why a new year is needed

2024 and 2025 were used to compare models and to decide what to keep, so their scores may be slightly optimistic.
Chronos-2 may also have seen 2024 prices during its pretraining. Both pretrained models were released before 2026, so
2026 is new for all of them.

## Models, frozen

All models get the same three hourly series: past prices, the day-ahead demand forecast, and the day-ahead wind + solar
forecast. All except Chronos-2 also get the day of the week.

| Model | Fixed settings |
|---|---|
| **Mix (final choice)** | Plain 50/50 average of the Chronos-2 and TabPFN-2 forecasts. Each quantile is averaged the same way |
| Chronos-2 | `amazon/chronos-2`, revision `915ec436`, no fine-tuning, last 85 days as context, median forecast |
| TabPFN-2 | `tabpfn==10.5.0`, V2 regressor weights with default settings, seed 42, last 1,449 days as context, refreshed every 7 days, median forecast |
| LEAR | Average of 4 training windows (56, 84, 1092, 1456 days), re-trained every 7 days: `scripts/11_lear_4windows.py` |
| DNN | Average of the 4 networks in `results/DE_RECENT/tables/dnn_settings.json`, chosen on 2023, 1,456-day window, re-trained every 7 days: `scripts/09_dnn.py` |
| Naive | Same day last week for Monday, Saturday and Sunday, otherwise yesterday |

"Re-trained" and "refreshed" mean the same fixed recipe is applied to newer past days. No setting is changed using 2026.

## Data

- **Period:** 1 January to 31 December 2026, every hour. If the official data is incomplete when the test is run, the
  test ends on the last complete day, and that date is reported.
- **Source and cleaning:** SMARD, with the same code as before (`src/epf/smard.py`). Prices are hourly.
- **Missing values:** a day with any missing price or forecast in the source, apart from clock changes, is left out for
  every model, and the days are listed.

## What counts as success

The main score is the mean absolute error (MAE, €/MWh) over all hours. Model A **beats** model B only if all three hold:

1. A has the lower MAE.
2. The one-sided Diebold-Mariano test gives p < 0.05.
3. The 95% interval of the daily gain, from resampling whole weeks, is above zero.

Otherwise the result is "no clear difference".

| | Comparison | 2024 | 2025 |
|---|---|---|---|
| **Main** | The mix beats LEAR | 9.97 vs 12.37 | 9.66 vs 12.42 |
| Second | TabPFN-2 beats LEAR | 10.50 vs 12.37 | 9.77 vs 12.42 |
| Second | Chronos-2 beats LEAR | 10.82 vs 12.37 | 10.84 vs 12.42 |
| Second | The mix beats TabPFN-2 alone | 9.97 vs 10.50 | 9.66 vs 9.77 |
| Second | TabPFN-2 beats Chronos-2 | 10.50 vs 10.82 | 9.77 vs 10.84 |

The main comparison decides the conclusion. The others are reported as they come out.

Also reported, without a pass mark: error on the 5% highest prices and on negative prices, months won, pinball loss,
how often the 80% range contains the real price, and the battery capture rate.

## Rules

1. The test is run once, and the result is published whatever it is.
2. Nothing is tuned, added or removed after seeing a 2026 score.
3. If a bug is found afterwards, both the original and the corrected result are reported, with the reason.
4. Any idea that comes from the 2026 results needs a later year to be tested.

## What was tried and left out

Average error in 2024 / 2025:

| Idea | Result | Decision |
|---|---|---|
| Fine-tuning Chronos-2 (LoRA; 3, 12, 48 months) | 2025 only: 11.30, 10.77, 10.87 against 10.84 without. No significant gain, and 3 months was worse | Left out |
| Mixing Chronos-2 with LEAR | 10.84 / 10.87 against 10.82 / 10.84 for Chronos-2 alone | Left out |
| Mixing Chronos-2 with the DNN | 11.09 / 10.78 against 10.82 / 10.84 | Left out |
| Gas, coal and CO2 prices in Chronos-2 | 11.44 / 11.30 against 10.82 / 10.84: worse | Left out |
| Gas, coal and CO2 prices in the DNN | 12.84 / 12.23 against 13.03 / 12.36: small, not significant | Left out |
| Public holidays | Checked errors only: the mix does no worse on holidays than on normal weekdays | Not added |

Gas, coal and CO2 prices were not tested in TabPFN-2.

## Known limits

- SMARD publishes the wind and solar forecast at about 18:00 the day before delivery, after the noon auction. Every
  model gets this same small advantage, so real-world errors would probably be a little higher.
- LEAR and the DNN are re-trained weekly here, while the literature re-trains them daily. The DNN is also a lighter
  version than the published one.
- One market and one year. The result may not hold elsewhere.

Built with PriorLabs-TabPFN.

## Notes added after the plan was fixed

- **26 December 2026, before any 2026 price was downloaded:** the test is run now instead of waiting for the year to
  end. As the Data section allows, it stops on the last complete day available today and will not be extended later.
- **26 December 2026, before any 2026 score was computed:** one extra check is added. The best-practice guide by Lago et
  al. (arXiv:2008.08004) asks for daily re-training, while LEAR is re-trained weekly here, which could make it look
  weaker than it is. The mix is therefore also compared with the same 4-window LEAR re-trained **every day**, using the
  same three conditions. The main comparison does not change. If the mix beats the weekly LEAR but not the daily one,
  both results are reported together and the conclusion says so.
