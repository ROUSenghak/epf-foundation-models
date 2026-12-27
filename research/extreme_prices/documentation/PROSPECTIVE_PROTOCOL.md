# Prospective test on 2027

2026 had been looked at before this study began, so only new data can confirm the findings. This protocol is written on
27 December 2026, before any 2027 price exists. The commit date is the proof.

## Rules

1. **Period:** delivery days 1 January – 31 December 2027. An interim look is allowed on 1 July 2027 for data problems only, without scores.
2. **Frozen:** event definitions and settings in `configs/protocol.yaml`, models in `configs/selected.yaml`, the base models of
   `TEST_PLAN_2026.md`, and the code of the commit that adds this file. Monthly re-fits continue with the same recipe.
3. **Forecasts are stored before the auction.** Every day at 11:30 (Berlin time) the strict models (settings A and W) are run and the file is
   committed with its time stamp. A day without a stored forecast counts as "no alert".
4. **Vintages are stored too:** the demand forecast at 11:30 and the wind + solar forecast at 18:30, to measure how much they are revised.
5. Setting B may be run afterwards as a benchmark and is labelled retrospective.

## Primary comparisons

| | Comparison | Measure |
|---|---|---|
| P1 | Selected classifier against the best direct score, high prices, setting W | average precision |
| P2 | The same for negative prices, setting W | average precision |
| P3 | Setting W against setting A, high prices, classifier | average precision |

Support needs a positive difference, a 95% interval above zero (days resampled in blocks of 7, 1,000 draws) and a Holm-adjusted
p-value below 0.05 over the three. All other results are secondary.

## Alerts

The cut-off is the one that would have used 10 false-alarm hours per 30 days in the 18 months before 2027. Reported: hours, days and episodes
found, false alarms per 30 days, and the ten most severe episodes.

## If something goes wrong

- Bug found later: the original and the corrected result are both reported.
- Market change (new price limits, new product length): the test continues; results before and after are also shown separately.
- Fewer than 30 high-price days in 2027: P1 and P3 are reported as inconclusive, whatever the p-value.
