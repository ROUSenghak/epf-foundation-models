# Results

All numbers come from the tables in [results/metrics](../results/metrics) and [results/tables](../results/tables). 2026 = 1 January to 26 December, 360 days.
**AP** = average precision: 1 is perfect, guessing gives the share of extreme hours. **Setting B** uses the wind + solar forecast published after the auction and is therefore retrospective.

## In short

1. **Many extremes can be flagged one day ahead, at the price of many false alarms.** With data available before the auction (setting W) and a cut-off fixed in advance, the classifier caught an extreme hour on 50 of the 52 high-price days of 2026 and 88% of the high hours.
   It also gave 19 false hours per 30 days instead of the planned 10, and more than half of its alarm days had no high hour (59 days). The retrospective setting B caught all 52 days, with 24 false hours per 30 days and 55 false days.
2. **None of the eight planned improvements was supported.** Classifiers, extra uncertainty inputs, Pareto tails, regime models and failure classifiers did not clearly beat simple alternatives.
3. **The information counts, and when it arrives.** With one and the same model, AP for high prices is 0.40 without a wind and solar forecast for the day, 0.62 with archived weather forecasts that were public before the auction, and 0.64 with the late official forecast.
4. **The spike that started the project stays almost invisible.** On 20 January 2025 the selected classifier gave 1.3% for 17:00, below its alarm limit of 4.5%. Of 37 scores compared with their own cut-off, only the random forest raised an alarm, and only just (16.2% against 15.2%; [table](../results/tables/spike_2025_01_20.csv)).

## The planned tests

2026, 7-day block bootstrap (1,000 draws), Holm correction over the eight.

| | Comparison | New | Simple | Difference [95% interval] | p (Holm) | Verdict |
|---|---|---|---|---|---|---|
| H1 | High: classifier against scaled TabPFN-2 forecast (AP) | 0.664 | 0.601 | +0.063 [−0.089, 0.212] | 1.00 | Inconclusive |
| H1n | Negative: classifier against place of zero in the range of the mix (AP) | 0.885 | 0.889 | −0.004 [−0.015, 0.009] | 1.00 | No useful effect |
| H2 | High: adding uncertainty and disagreement (AP) | 0.664 | 0.713 | −0.049 [−0.102, −0.009] | 0.20 | No useful effect (the estimate is negative) |
| H2n | Negative: the same (AP) | 0.877 | 0.879 | −0.002 [−0.028, 0.035] | 1.00 | No useful effect |
| H3 | High: Pareto against empirical residual tail (log loss) | 0.0335 | 0.0334 | 0.0001 worse [0.0000, 0.0003] | 0.11 | No useful effect |
| H4 | Soft regime mixture against the mix (MAE) | 14.12 | 13.74 | 0.39 worse [−0.53, 1.19] | 1.00 | Not supported |
| H5 | Large errors: classifier against width / limit (AP) | 0.366 | 0.385 | −0.019 [−0.055, 0.025] | 1.00 | No useful effect |
| H6 | Battery: regime mixture against the mix (€ per day) | 248.13 | 248.21 | −0.08 [−0.55, 0.54] | 1.00 | Not supported |

Strict setting A, reported next to H1 and H1n: high −0.028 [−0.102, 0.046]; negative +0.018 [−0.008, 0.054].

*No useful effect* means that the upper end of the interval is below the smallest gain set in advance (0.05 AP, 1% of log loss). For H4 and H6 no such margin was set, so they are only "not supported".

## RQ1 and RQ2: when extremes happen

- **Counts.** High hours: 153 (2024), 83 (2025), 162 (2026). Negative hours: 457, 573, 462. Above 200 €/MWh: 129, 162, **1,329**.
- **Memory.** From 2019 to 2026, after a high-price day the next day is one too in 45% of cases; with shuffled days it would be 15%. For negative prices: 50% against 15%.
- **Calendar.** High hours cluster in the evening (18–21 h), negative ones around midday in spring and summer.
- **Market.** In high hours of 2026 residual demand averaged 54.8 GW, in other hours 27.7 GW. Negative hours: −2.4 GW.
- **Not enough on its own.** From 2023 to 2026, even in the top tenth of residual demand, only 10.9% of hours are high; in the lowest tenth 45% are negative.

## RQ3: classifier or simple threshold?

2026, setting B:

| Score | High: AP | Negative: AP |
|---|---|---|
| Selected classifier | 0.664 | 0.885 |
| Best other trained classifier, picked on 2026 | 0.665 (random forest) | 0.901 (boosted trees) |
| Mix, scaled / range | 0.656 / 0.654 | – / 0.889 |
| Mix, forecast − limit | 0.654 | 0.889 |
| TabPFN-2, forecast − limit | 0.582 | 0.906 |
| Chronos-2, own probability | 0.641 | 0.871 |
| LEAR, forecast − limit | 0.607 | 0.844 |
| Copy of a past day | 0.303 | 0.477 |
| *TabPFN-2 as classifier (exploratory)* | *0.643* | *0.903* |

- The baseline chosen on validation (scaled TabPFN-2) was not the best direct score of 2026. Against the scaled mix, the lead of the classifier shrinks to 0.008. This comparison was made after seeing 2026.
- **Good probabilities do not need a classifier either.** For high prices the classifier beats the planned direct score turned into a probability (Brier 0.0096 against 0.0123, log loss 0.032 against 0.044; the intervals exclude zero). But the mix with an empirical residual tail is
  just as good: Brier 0.0096, difference 0.0001 [−0.0016, 0.0016]. For negative prices the classifier does not beat the direct score turned into a probability (Brier 0.0159 against 0.0155), but it has a better Brier score than the residual tail
  (by 0.0015 [0.0004, 0.0026]). All of this is secondary and uncorrected ([table](../results/metrics/review_checks.csv)).
- **Alarms drift.** With the cut-off from 2024–2025, false alarms for high prices more than doubled, to 23.8 hours per 30 days. For negative prices they stayed at 9.7.

**All alarms of the selected classifiers, 2026**, cut-off from validation (budget: 10 false hours per 30 days):

| Event | Setting | Hours caught | Days caught | Alarm hours that were right | False hours per 30 days | Alarm days without any event |
|---|---|---|---|---|---|---|
| High | A strict | 77% | 46 of 52 | 27% | 28.3 | 87 |
| High | **W in time** | **88%** | **50 of 52** | **38%** | **19.2** | **59** |
| High | B retrospective | 94% | 52 of 52 | 35% | 23.8 | 55 |
| Negative | A strict | 59% | 60 of 88 | 68% | 10.5 | 19 |
| Negative | **W in time** | **77%** | **69 of 88** | **68%** | **13.9** | **29** |
| Negative | B retrospective | 82% | 76 of 88 | 77% | 9.7 | 19 |
| Above 200 €/MWh | B retrospective | 94% | 144 of 159 | 79% | 28.3 | 31 |

**Above 200 €/MWh** (setting B, 1,329 hours, guessing gives 0.154): the classifier and the mix (place of the limit in the range) both reach AP 0.958. The event became common in 2026, and AP rises with frequency, so this must not be compared with the 0.664 for the rolling limit.
- With fixed limits of 150 to 300 €/MWh, classifier and direct score are practically equal (differences between −0.001 and +0.005).

## Information timing

One base model (Chronos-2), one recipe, 2026:

| | Strict | Strict + weather | Retrospective |
|---|---|---|---|
| Error of the price forecast (MAE, €/MWh) | 24.2 | 18.2 | 15.0 |
| High: AP, read directly | 0.399 | 0.619 | 0.641 |
| High: AP, classifier | 0.372 | 0.636 | 0.648 |
| Negative: AP, read directly | 0.653 | 0.804 | 0.871 |
| Negative: AP, classifier | 0.670 | 0.810 | 0.881 |

The strict 0.40 is the value of this one model, which gets no wind or solar input for the day. The best strict score of 2026 (scaled mix of Chronos-2 and LEAR) reached 0.42. Against that, the gain from weather is still about 0.20.

- Weather against strict: high +0.221 [0.145, 0.271], negative +0.151 [0.077, 0.242] (read directly). These are secondary results without correction, but far from zero.
- Late forecast against weather: high +0.022 [−0.006, 0.050], negative +0.067 [−0.014, 0.174]. High: at most a small gain. Negative: inconclusive, the gap could be larger than 0.05.
- **An operational alarm is possible, but noisy.** In setting W the selected classifier caught the ten most severe high-price episodes; the table of alarms above gives the rest.
- **The choices for A, W and 200 €/MWh were frozen after the 2026 results of setting B were known.** They follow a rule that was written before (commit `cbe52a9`) and leaves no freedom, but the order should be known.
- **The price forecast itself suffers more than the earlier study assumed.** Its README first expected real-world errors to be "a little higher" without the late forecast (corrected on 27 December 2026). For Chronos-2 they are 61% higher, or 21% higher with archived weather.

## RQ4: uncertainty and disagreement

- **On their own, both carry some signal.** In the tenth of hours with the widest range (July 2024 – 2026) the error of the mix is 36 €/MWh against 9 in the others, and 13% of the hours are high against 0.2% (figure 08).
- **Disagreement alone is weak:** AP 0.24 for high prices, 0.19 for negative prices.
- **On top of the point forecasts they add nothing to the ranking.** AP for high prices: 0.714 without, 0.664 with (2026, same settings). Negative: 0.882 against 0.877.
- **They may improve the probabilities for negative prices.** With the same settings the log loss falls from 0.0570 to 0.0522 (gain 0.0049 [0.0010, 0.0089]). With settings chosen separately for each version, as in H2n, the gain is 0.0013 and unclear. For high prices there is no such gain. Secondary and uncorrected.
- On validation, the uncertainty group had also improved the ranking for negative prices (0.871 → 0.904). That did not carry over to 2026.

## RQ5: extreme value theory

- Raw prices of 2023–2025 have a heavy upper tail (ξ about 0.4), but its shape changes from year to year (−0.37 to 0.52), so return levels say little about next year.
- Pareto and empirical tail give the same probabilities, also at 300 €/MWh (log loss 0.0332 and 0.0330).
- **The normal tail fails:** the 99.9% level was exceeded in 61 hours of 2026; about 9 were expected, 10 occurred with either other tail. This holds after scaling by the forecast range; without it the other two give 19 and 21.
- **Scaling by the forecast range is what helps:** log loss 0.033 instead of 0.047 for high prices.

## RQ6: regime-aware forecasts

| 2026, MAE in €/MWh | All | Normal | High | Negative |
|---|---|---|---|---|
| Mix | 13.74 | 11.65 | 106.4 | 17.5 |
| Regimes, soft | 14.12 | 12.47 | 74.4 | 21.7 |
| Regimes, median | 13.74 | 12.19 | 78.7 | 17.9 |
| Correction without regimes | 13.29 | 11.60 | 89.1 | 16.1 |
| True regime known (not a forecast) | 13.66 | 11.73 | 89.7 | 20.5 |

The regime model cuts the error in high hours by 30%, but pays for it in the other 98%. A correction *without* regimes had the lowest error (gain 0.44, p = 0.057); it was not a planned hypothesis.

## Forecast failure

- The width of the forecast range, divided by the recent error limit, ranks large errors best (AP 0.385; share of large errors 6.7%). Trained classifiers do not beat it. Disagreement gets 0.249.
- Leaving out the 20% most doubtful hours (widest range) lowers the error of the other hours from 13.7 to about 9.8 €/MWh; with width / limit it is 9.9. Leaving out whole days helps less: about 11.3.

## RQ8: value (simulation, not realised profit)

- A 1 MW / 2 MWh battery scheduled on the mix reaches 97.6% of perfect foresight; on LEAR 97.1%; on the average of the last 28 days 92.0%. **There is almost nothing left to gain**, whatever the forecast of spikes.
- Losing the late forecast costs more than the choice between the trained models: strict Chronos-2 reaches 94.3%. Simple rules cost more still (copy of a past day 88.0%).
- **When protection is cheap, a probability is worth more than a yes/no forecast.** For a user whose protection costs 5% of the loss it avoids, acting on the classifier reaches 86% of the value of perfect knowledge, acting on the residual-tail probability 82%, and acting only when the forecast itself crosses the limit 43%. When protection is expensive, this advantage is gone:

| Share of perfect knowledge, by cost of protection | 5% | 10% | 30% | 50% | 70% |
|---|---|---|---|---|---|
| High: classifier | 0.86 | 0.76 | 0.49 | 0.28 | 0.06 |
| High: mix + residual tail | 0.82 | 0.74 | 0.49 | 0.33 | 0.13 |
| High: yes/no forecast | 0.43 | 0.42 | 0.38 | 0.31 | 0.14 |
| Negative: classifier | 0.91 | 0.87 | 0.71 | 0.60 | 0.47 |
| Negative: mix + residual tail | 0.91 | 0.87 | 0.70 | 0.57 | 0.33 |
| Negative: yes/no forecast | 0.60 | 0.62 | 0.60 | 0.57 | 0.48 |

## RQ7: robustness

- **Definitions** (20 variants of "high"): the difference between classifier and direct score lies between −0.024 and +0.063. The interval excludes zero in four: three positive (95% limit with 90 and 180 days, 97.5% with 365), one negative (above 150 €/MWh, −0.001). These 20 intervals are not corrected for multiple testing.
- **Periods:** for high prices the classifier leads in three of four quarters of 2026, and in both parts of the validation period, on which it was chosen. No interval lies above zero. Negative prices around zero throughout.
- **Training data:** with only the last 365 days the high-price classifier falls to 0.545.
- **Block length** (3, 14, 28 days) changes no verdict.
