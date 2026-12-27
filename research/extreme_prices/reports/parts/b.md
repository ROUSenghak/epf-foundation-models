## 8. Results

Everything here refers to 2026 unless stated otherwise. The complete tables are in [RESULTS.md](../documentation/RESULTS.md).

### 8.1 When extremes happen (RQ1, RQ2)

![Extreme hours, how long they last and how they cluster](../results/figures/05_episodes_and_clustering.png)

Figure 1: **Extremes come in groups.** (a) Share of episodes that last at least a given number of hours. (b) Days between event days; dotted: if events were spread at random. (c) Chance of another event day after an event day; dotted: the average day. 2019–2026.

Extremes have memory. From 2019 to 2026, after a day with a high price, the next day has one too in 45% of cases. If the same days were shuffled, it would be 15%. For negative prices it is 50% against 15%.

They also have a schedule. High prices gather between 18:00 and 21:00, negative ones around midday in spring and summer. And they sit at the two ends of **residual demand**, the demand left after wind and sun.

![Residual demand and extreme prices](../results/figures/06_residual_demand.png)

Figure 2: **High prices need a tight system, negative prices a full one.** (a) Every point is one hour of 2024–2026. (b) Residual demand in normal, negative and high hours.

But a tight system is not enough. From 2023 to 2026, even in the top tenth of residual demand only 11% of the hours are high. In the lowest tenth, 45% are negative. This is why negative prices are easier to predict.

### 8.2 Classifier or simple threshold (RQ3)

![Precision and recall in 2026](../results/figures/09_precision_recall.png)

Figure 3: **Precision and recall in 2026.** Every point on a line is one alarm cut-off; up and to the right is better. (a) High prices. (b) Negative prices. Average precision in brackets.

| 2026, retrospective | High: AP | Negative: AP |
|---|---|---|
| Selected classifier | 0.664 | 0.885 |
| Direct score chosen on validation | 0.601 | 0.889 |
| Mix, forecast − limit | 0.654 | 0.889 |
| LEAR, forecast − limit | 0.607 | 0.844 |
| Copy of a past day | 0.303 | 0.477 |

For **negative prices** the answer is clear: a classifier brings no useful gain (−0.004, interval −0.015 to 0.009).

For **high prices** it is open: +0.063, interval −0.089 to 0.212. Part of this lead comes from the choice of opponent. The direct score chosen on validation (scaled TabPFN-2) was not the best one of 2026; against the scaled mix, the lead is only 0.008 (a comparison made afterwards).

Is a classifier at least better at stating a **probability**? For high prices it beats the planned direct score turned into a probability (Brier score 0.0096 against 0.0123). But the mix with an empirical error tail (section 8.4) is just as good (0.0096), without a classifier. For negative prices the direct score turned into a probability is as good as the classifier (0.0155 against 0.0159).

**Alarms in practice.** The cut-off was fixed on 2024–2025, for 10 false hours per 30 days. In 2026:

| | High: in time (W) | High: retrospective (B) | Negative: in time (W) | Negative: retrospective (B) |
|---|---|---|---|---|
| Days caught | 50 of 52 | 52 of 52 | 69 of 88 | 76 of 88 |
| Hours caught | 88% | 94% | 77% | 82% |
| Alarm hours that were right | 38% | 35% | 68% | 77% |
| False hours per 30 days | 19.2 | 23.8 | 13.9 | 9.7 |
| Alarm days without any event | 59 | 55 | 29 | 19 |

Few high-price days are missed, but **more than half of the alarm days for high prices are false**, and the planned budget is exceeded in three of the four cases. A fixed cut-off did not hold its false-alarm rate when the market changed.

### 8.3 Information, uncertainty and disagreement (RQ4)

**Timing is the largest effect in this study.** We gave one model, Chronos-2, three sets of information:

![What the late wind and solar forecast is worth](../results/figures/20_information_timing.png)

Figure 4: **The same model with three sets of information.** (a) Average precision of the alarms for high and negative prices. (b) Error of the Chronos-2 price forecast. All 2026.

Without any wind and solar forecast for the day, AP for high prices is 0.40 (the best strict score of any kind reached 0.42). Archived weather forecasts, public before the auction, lift it to 0.62 (+0.22, interval 0.14 to 0.27). The late official forecast adds only 0.02 more, not clearly different from zero. For negative prices the steps are 0.65, 0.80 and 0.87; there the late forecast may still add something (+0.07, interval −0.01 to 0.17).

So most of the detection skill can be had **in time**.

**Uncertainty and disagreement** look promising on their own. In the tenth of hours with the widest forecast range (July 2024 to 2026), the error of the mix is four times as large as in the others, and 13% of the hours are high instead of 0.2%.

![Uncertainty and disagreement](../results/figures/08_uncertainty_and_disagreement.png)

Figure 5: **Both signals rise with the error, the width of the range more clearly.** (a) Hours sorted into ten groups by the width of the range or by the disagreement between the models: error of the mix and share of high hours, with 95% intervals. (b) Share of high hours at the same distance between forecast and limit, for wide and narrow ranges.

But once the point forecasts are known, they add nothing to the ranking of hours. For high prices AP was 0.664 with them and 0.713 without (interval of the difference −0.102 to −0.009; not significant after correction). A likely reason is that models with the same blind spot do not disagree about it. One secondary result points the other way: for negative prices, with equal settings, they improved the log loss from 0.057 to 0.052.

### 8.4 Extreme value theory (RQ5)

A Pareto tail and plain counting of past errors give the same probabilities: log loss 0.0335 and 0.0334. The likely reason: with two years of hourly errors, the limit rarely lies beyond everything seen before. A normal tail, in contrast, is clearly wrong: its 99.9% level was exceeded in 61 hours instead of 9 (10 with the other two).

![Tail diagnostics](../results/figures/07_evt_diagnostics.png)

Figure 6: **Pareto tails fit the bulk of the excesses, but the largest values bend away.** (a) Raw prices, 2023–2025. (b) Forecast errors divided by the range, 2024–2025. From left to right: mean excess, tail shape, fitted against observed quantiles. Bands: 95%.

What helps is not the shape of the tail but its **scale**. Dividing errors by the width of the forecast range lowers the log loss from 0.047 to 0.033.

### 8.5 Regime-aware forecasts (RQ6)

The regime mixture cuts the error in high hours from 106 to 74 €/MWh. It pays with larger errors in all others, so the total error does not improve (14.12 against 13.74).

![Regime forecasts](../results/figures/13_regime_forecasts.png)

Figure 7: **A better forecast in extreme hours has a price in all others.** Change in mean absolute error against the mix, for all, normal, high and negative hours. Left of zero is better.

A single correction without regimes had the lowest error of all (13.29, p = 0.057). It was not a planned hypothesis and needs a fresh test.

### 8.6 Knowing when the forecast will fail

The best warning is also the simplest: the width of the forecast range compared with recent errors (AP 0.385, where guessing gives 0.067). A trained classifier does not beat it (0.366). Leaving out the 20% of hours with the widest range lowers the error of the others from 13.7 to about 9.8 €/MWh.

![Error after leaving out doubtful hours](../results/figures/14_risk_coverage.png)

Figure 8: **The width of the range is a useful warning light.** Error of the remaining forecasts after leaving out (a) the most doubtful hours and (b) the most doubtful days of 2026.

### 8.7 What it is worth (RQ8)

These are simulations, not profits. A battery of 1 MW and 2 MWh scheduled on the mix reaches 97.6% of what perfect foresight would earn. The regime mixture reaches the same. Even the average price curve of the last 28 days reaches 92%. A battery that shifts energy within one day needs the *order* of the hours, not the height of the peak.

For someone who must decide whether to protect against an extreme hour, probabilities pay **when protection is cheap**. If protection costs 5% of the loss it avoids, acting on the classifier's probability reaches 86% of the value of perfect knowledge. The mix with an error tail reaches 82%. Acting only when the forecast itself crosses the limit reaches 43%. If protection costs half of the loss or more, the classifier loses this lead for high prices.

## 9. Statistical tests and robustness (RQ7)

![Planned tests](../results/figures/12_hypothesis_tests.png)

Figure 9: **Planned comparisons measured in average precision.** Points: difference on 2026. Lines: 95% intervals from resampling weeks. After correction for several tests, none is significant.

| | Verdict |
|---|---|
| H1 classifier, high prices | inconclusive |
| H1n classifier, negative prices | no useful effect |
| H2, H2n uncertainty and disagreement | no useful effect |
| H3 Pareto tail | no useful effect |
| H4 regime mixture | not supported |
| H5 failure classifier | no useful effect |
| H6 battery value of regimes | not supported |

**None of the eight is supported.** We also changed the definition of "high" (20 variants), the season, the training window and the block length of the bootstrap. The difference between classifier and direct score stays between −0.024 and +0.063 for all 20 definitions (four uncorrected intervals exclude zero, three of them in favour of the classifier), and no verdict changes with the block length.

![Robustness](../results/figures/16_robustness.png)

Figure 10: **Classifier against direct score under other choices.** (a) Other definitions of a high price. (b) Other periods. (c) Other training data. Lines: 95% intervals, not corrected.

## 10. When it fails

![Case studies, picked by rule](../results/figures/17_case_studies.png)

Figure 11: **Seven days picked by rule, not by hand.** (a) The spike that started the project. (b, c) The most severe high and negative prices with an alarm. (d) The most confident false alarm. (e) The largest error with a narrow range. (f) The largest disagreement. (g) The day on which a simple copy beat the mix by the most.

- **20 January 2025, the spike that started this project, would have been missed.** The selected classifier gave 1.3% for 17:00; an alarm needs 4.5%. Of 37 scores compared with their own cut-off, only the random forest crossed it, barely (16.2% against 15.2%). The mix put the 90% level at 289 €/MWh; the price was 583. Residual demand was high, at 66 GW. But since 2023, 41 earlier hours had been about as tight, and 36 of them stayed below their limit.
- **3 December 2026**, the most severe episode of 2026, was flagged with 91%, but the price (937) was still double the forecast (475). Detecting and quantifying are different problems.
- **5 June 2026** was the most confident false alarm: 84% for an hour that ended at 189, not far below the limit of 218.
- **18 June 2026**: the range was narrow and the forecast was 100 €/MWh too low. A narrow range is not a guarantee.

The inputs know nothing about power plant outages, fuel prices or neighbouring countries. We suspect that some of the surprises come from there, but have not tested it.

## 11. Practical implications

1. **Start from a good probabilistic price forecast** and read the alarm from it. A separate detector is optional.
2. **Invest in inputs that arrive in time.** Archived weather forecasts, free for research, recovered most of what the late official forecast provides.
3. **State the timing of every input.** The error of Chronos-2 is 61% higher without the late forecast (24.2 against 15.0 €/MWh). Results obtained with it should not be read as achievable in practice.
4. **Use the width of the range as a warning light,** relative to recent errors.
5. **Give users probabilities,** above all when protection is cheap, and re-check the alarm cut-off regularly.

## 12. Limitations

The most important ones; the full list is in [LIMITATIONS.md](../documentation/LIMITATIONS.md).

- 2026 is not an untouched test year, and the rolling limit was chosen partly with knowledge of 2026 prices.
- 52 high-price days in one market. Differences below about 0.12 AP cannot be seen for high prices.
- The main comparisons use a forecast that is published after the auction.
- TabPFN-2 has no strict version and no quantiles beyond 10% and 90%.
- Chronos-2 may have seen part of the price history before 2025 during pretraining.

## 13. Conclusion

Can we anticipate extreme electricity prices? **Many of them, yes, one day ahead, with many false alarms.** Using only data available before the auction, the alarm caught 50 of 52 high-price days, and 59 further alarm days were false. Negative prices are the easier case. High prices are harder but far from random. We found no clear need for a special model: a good forecast, compared with a sensible limit, does most of the work.

More refined tools, from classifiers over tail theory to regimes, gave no clear gain. Information did: knowing tomorrow's wind and sun *before* the auction mattered more than any of these refinements.

And some spikes stay out of reach. The one of 20 January 2025 looked like an ordinary tight evening to 36 of the 37 scores we compared.

## 14. Future work

- **A clean test on 2027.** The rules are written down in [PROSPECTIVE_PROTOCOL.md](../documentation/PROSPECTIVE_PROTOCOL.md), with forecasts stored before each auction.
- **Inputs that explain surprises:** outages with time stamps, fuel prices, neighbouring markets, newer weather runs.
- **Test the simple correction without regimes** as a planned hypothesis.
- **A strict TabPFN-2** and its full predicted distribution.
- **Alarm cut-offs that adapt** to the market.

## References

