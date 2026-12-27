---
title: "Can We Anticipate Extreme Electricity Prices?"
subtitle: "A Comparative Study of Statistical Learning, Extreme Value Theory and Foundation Models"
date: "27 December 2026"
---

## Abstract

Forecasts of electricity prices are good on average and poor in the hours that hurt. We ask whether extreme hours of the German day-ahead market can at least be *anticipated* one day ahead. An hour is *high* if its price exceeds
the 99% quantile of the past 90 days, and *negative* if it is below zero. We compare classifiers with alarms read directly from the forecasts of LEAR, a neural network, Chronos-2 and TabPFN-2, and we test forecast uncertainty, model
disagreement, extreme value theory, regime models and failure prediction. Models were chosen on July 2024 to December 2025 and evaluated on 2026. **None of eight planned improvements was supported.** For negative prices, a classifier brings no useful
gain over a direct score (average precision 0.885 against 0.889). For high prices the comparison is inconclusive (0.664 against 0.601, 95% interval of the difference −0.089 to 0.212). Pareto tails do no better than counting past errors. **The largest effect comes from
information.** Without a wind and solar forecast, one and the same model reaches an average precision of 0.40 for high prices; with archived weather forecasts that were public before the auction, 0.62; with the official forecast,
published after it, 0.64. With data available in time, alarms caught an extreme hour on 50 of 52 high-price days, but more than half of the alarm days were false. Some spikes, such as that of 20 January 2025, stay nearly invisible. 2026 was not an entirely untouched test year, so a prospective protocol for 2027 is provided.

## 1. Introduction

Every day at noon an auction sets the German electricity price for each hour of the next day. Most hours are ordinary. A few are not: on
20 January 2025 the hour from 17:00 cost 583 €/MWh, and on 1 May 2026 the price fell to −499 €/MWh. For a battery, a factory
or a wind farm, these few hours can matter more than all the others.

An earlier study in this repository showed that two pretrained models, Chronos-2 and TabPFN-2, forecast German prices better than the standard
statistical model, without any training on German prices. Their simple average (the *mix*) had the lowest error in 2024, 2025 and 2026. But it still
misses the largest spikes: for the hour above, it said 221.

Forecasting the exact height of a spike may be too much to ask. This report asks for less: **can we say, the day before, that an extreme hour is likely?**

### Research questions

| | Question | Section |
|------|------------------------------------------------------------|--------|
| RQ1 | How often do extremes occur, how long do they last, and do they cluster? | 8.1 |
| RQ2 | Under which market conditions do they occur? | 8.1 |
| RQ3 | Does a dedicated classifier beat a simple threshold on a price forecast? | 8.2 |
| RQ4 | Do the uncertainty of foundation models, and their disagreement, give early warning? | 8.3 |
| RQ5 | Does extreme value theory improve tail probabilities? | 8.4 |
| RQ6 | Does it help to forecast with separate rules for calm and extreme hours? | 8.5 |
| RQ7 | Are the findings significant, stable and robust? | 9 |
| RQ8 | Is any of this worth money? | 8.7 |
| Extra | Can we tell in advance when the forecast will fail badly? | 8.6 |

## 2. Why it matters

- **A price forecast is judged on average, a user is hurt in the tail.** A model can have the lowest mean error and still miss each spike.
- **An alarm can be useful even when the number is wrong.** Knowing that tomorrow evening is unusual is enough to keep a battery full or move a load.
- **The baseline is rarely tested.** Many studies train a spike classifier. Few compare it with the obvious alternative: take a good price
  forecast and check whether it exceeds the limit.
- **Timing decides usefulness.** Much research, including the earlier study here, uses the wind and solar forecast that is published *after* the auction.

## 3. Related work

The full review, with what was read of each source, is in [LITERATURE_REVIEW.md](../documentation/LITERATURE_REVIEW.md). The most relevant points:

- **Spike classification is old** (Zhao et al. 2007; Zareipour et al. 2011). For Germany, Hagfors et al. (2016) used one logit model per hour, with extremes defined as the top
  1% of the sample. Loizidis et al. (2025) classify days with negative prices.
- **The simple baseline is strong.** Zamudio López et al. (2024) found for Alberta that a thresholded LEAR forecast gave the best economic result.
- **Spikes persist** (Christensen et al. 2009, 2012), so yesterday's extremes belong into any model.
- **Foundation models get worse in extremes.** Pan and Aziz Ezzat (2026) and Bui et al. (2026) report roughly double the error. Lipiecki and Weron (2026) test the same
  two models on the same market as we do; we found no analysis of spikes in their text.
- **Good average coverage hides bad tails.** Agrawal and O'Sullivan (2026) show for Great Britain that a 90% interval covered only 6% of the hours above 200 GBP/MWh.
- **EVT is usually fitted to filtered price changes** (Byström 2005; Paraschiv et al. 2016), following McNeil and Frey (2000).
- **Disagreement is an imperfect signal of uncertainty** (Lahiri and Sheng 2010): models with the same blind spot are wrong together.

**What this study adds.** (1) A test of classifiers against thresholded forecasts with much stronger forecasts than earlier work. (2) A direct measurement of
what the late wind and solar forecast is worth. (3) A test of foundation-model uncertainty and disagreement as alarm signals, with a control model.
(4) A Pareto tail on the residuals of modern forecasts, compared with the plain empirical tail. (5) Prediction of large forecast errors. We found no earlier
study of (3), (4) and (5) for day-ahead prices; that does not prove there is none.

## 4. Data

Hourly data from SMARD, the platform of the German regulator: the day-ahead price for Germany-Luxembourg, the day-ahead demand forecast, and the day-ahead forecast
of wind and solar power. 1 October 2018 to 26 December 2026, 3,008 days.

| | Published | Before the auction? |
|---|---|---|
| Prices up to day D−1 | around 13:00 on D−2 | yes |
| Demand forecast for D | by 10:00 on D−1 | yes |
| **Wind + solar forecast for D** | **by 18:00 on D−1** | **no** |
| Weather runs at least 48 hours old (Open-Meteo archive) | D−2 to D−1 morning | yes |

This leads to three settings:

- **B, retrospective.** All inputs of the earlier study, including the late forecast. *Not achievable in real time.*
- **A, strict.** Demand for D is known, wind and solar only up to D−1.
- **W, strict + weather.** A plus our own wind and solar forecast: a monthly ridge regression that turns archived weather runs for 14 places into power.

**Known problems** (details in [DATA_AUDIT.md](../documentation/DATA_AUDIT.md)). The 2,325.83 €/MWh of 26 June 2024 is not in SMARD. Since 1 October 2025, hourly prices are
averages of four quarter-hours, which flattens peaks. Prices have a floor (−500, since 29 May 2026 −600). Which version of a forecast SMARD shows cannot be checked.

## 5. Problem formulation

Let $P_{d,h}$ be the price of day $d$, hour $h$, and $\mathcal F_d$ the information available when day $d$ is forecast.

**High price** (primary event): $\;Y^{\text{high}}_{d,h}=\mathbb 1\{P_{d,h}>u_d\}$, where $u_d$ is the 99% quantile of the $90\times 24$ hourly prices before day $d$.
**Negative price** (co-primary): $\;Y^{\text{neg}}_{d,h}=\mathbb 1\{P_{d,h}<0\}$. **Above 200 €/MWh** is a secondary event.

The rolling limit means *unusual for this season*, not *expensive*. A fixed limit cannot serve both 2020 (mean price 30) and 2026 (mean price 131).

The task is to estimate $\pi_{d,h}=\Pr(Y_{d,h}=1\mid\mathcal F_d)$ for all 24 hours at once, the day before.

## 6. Methods

### 6.1 Scores taken directly from a price forecast

No training is needed. With forecast $\hat P$, its quantiles $\hat q_\alpha$, and the 90-day median $m_d$:

$$
\text{point}: \hat P-u_d,\qquad \text{scaled}: \frac{\hat P-u_d}{u_d-m_d},\qquad \text{range}: \frac{\hat q_{.5}-u_d}{\hat q_{.9}-\hat q_{.5}}\ \ (\text{below the limit}).
$$

For Chronos-2 the probability of crossing the limit is also read from its 21 quantiles. Base forecasts: naive, LEAR, DNN, Chronos-2, TabPFN-2 and the mix.

### 6.2 Classifiers

Logistic regression (L2 and L1), random forest and gradient-boosted trees (LightGBM). Inputs in five groups:

| Group | Content |
|---|---|
| A | past prices, volatility, recent extremes, calendar |
| B | demand, wind and solar, residual demand and its ramps |
| C | point forecasts of the base models |
| D | their ranges, tail quantiles, recent errors and recent coverage |
| E | differences between the base models |

Prices enter as $(P-m_d)/(u_d-m_d)$, so that cheap and expensive years look alike. Every model is re-fitted at the start of each month on earlier days only. Classes are not re-balanced by
resampling, because that distorts probabilities.

### 6.3 Extreme value theory

For a high level $v$, excesses follow approximately a generalised Pareto distribution (GPD): $\Pr(X-v>x\mid X>v)=(1+\xi x/\sigma)^{-1/\xi}$. The sign of $\xi$ tells whether the tail
is heavy ($\xi>0$), exponential ($0$) or bounded ($<0$).

Applied to raw prices, this only describes the past. To get tomorrow's probability, the tail is put on the standardised error of the mix:

$$
Z=\frac{P-\hat P}{s},\quad s=\frac{\hat q_{.9}-\hat q_{.1}}{2.56},\qquad \Pr(P>u\mid\mathcal F_d)=\Pr\!\left(Z>\frac{u-\hat P}{s}\right).
$$

The body of $Z$ is empirical; beyond its 95% quantile the tail is GPD, empirical or normal. The three share everything else, so the comparison isolates the tail.

### 6.4 Regime forecasts

Each hour is negative, normal or high. With predicted probabilities $\pi_k$ and one ridge correction $g_k$ of the mix's error per regime:

$$
\hat P^{\text{soft}}=\hat P+s\sum_k \pi_k\,g_k(x).
$$

Variants: the most likely regime only, the median of the mixture, a correction without regimes, and an oracle that knows the true regime (not a forecast).

### 6.5 Forecast failure

A *large error* is an absolute error of the mix above the 95% quantile of its errors in the past 90 days. A classifier for it is compared with the plain width of the forecast range divided by that limit.

### 6.6 Value

A battery of 1 MW and 2 MWh (90% round-trip efficiency, one cycle a day, 5 €/MWh wear) is scheduled by mixed-integer optimisation on the *forecast* and paid at the *real* price. For alarms, the relative value of
acting is computed for users with different costs of protection.

## 7. Experimental design

| Period | Role |
|---|---|
| 2020 / 2024 to June 2024 | first training data (long / short span) |
| July 2024 – December 2025 | validation: choice of model, settings, baseline, cut-off |
| 1 January – 26 December 2026 | evaluation, 360 days |

**What 2026 is, and is not.** It was held out for models, settings and cut-offs. It is *not* an untouched test year: its forecast errors had been published before, and the rolling limit was chosen partly because of
2026 prices. The protocol, the corrections after a review, and the chosen models were committed locally before any detector was scored on 2026.

**Measures.** Average precision (AP) is primary: the average share of correct alerts over all recall levels. Its value for random guessing equals the event rate, so AP must not be compared between events. Also: recall at a
budget of 10 false-alarm hours per 30 days, Brier score, log loss, ROC-AUC and calibration. Errors on extreme hours alone are description only: judging models by them rewards exaggeration (Lerch et al. 2017).

**Inference.** 95% intervals and p-values from resampling blocks of 7 days (1,000 draws), so that dependence between hours and between neighbouring days is kept. Holm correction over the eight planned comparisons.

**Verdicts.** *Supported*: right sign, interval above zero and adjusted p < 0.05. *No useful effect*: the upper end of the interval is below the smallest gain of interest (0.05 AP, 1% of log loss). Otherwise *inconclusive*. With
162 high hours on 52 days, 2026 can reliably reveal only AP differences of about 0.12.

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

- Agrawal, O'Sullivan. Tail reliability in probabilistic electricity price forecasts. 2026, arXiv. [2611.03661](https://arxiv.org/abs/2611.03661)
- Ansari, Shchur, Küken et al. Chronos-2: from univariate to universal forecasting. 2025, arXiv. [2510.15821](https://arxiv.org/abs/2510.15821)
- Bui, Mascarenhas, Verstraeten et al. Empirical evaluation of time series foundation models for day-ahead and imbalance electricity price forecasting in Belgium. 2026, arXiv. [2605.17045](https://arxiv.org/abs/2605.17045)
- Byström. Extreme value theory and extremely large electricity price changes. 2005, Int. Review of Economics & Finance 14, 41–55. [10.1016/S1059-0560(03)00032-7](https://doi.org/10.1016/S1059-0560%2803%2900032-7)
- Christensen, Hurn, Lindsay. Forecasting spikes in electricity prices. 2012, Int. J. Forecasting 28, 400–411. [10.1016/j.ijforecast.2011.02.019](https://doi.org/10.1016/j.ijforecast.2011.02.019)
- Christensen, Hurn, Lindsay. It never rains but it pours: modeling the persistence of spikes in electricity prices. 2009, The Energy Journal 30, 25–48. [10.5547/issn0195-6574-ej-vol30-no1-2](https://doi.org/10.5547/issn0195-6574-ej-vol30-no1-2)
- Dimitriadis, Gneiting, Jordan. Stable reliability diagrams for probabilistic classifiers. 2021, PNAS 118. [10.1073/pnas.2016191118](https://doi.org/10.1073/pnas.2016191118)
- Ferro, Segers. Inference for clusters of extreme values. 2003, JRSS B 65, 545–556. [10.1111/1467-9868.00401](https://doi.org/10.1111/1467-9868.00401)
- Hagfors, Kamperud, Paraschiv, Prokopczuk et al. Prediction of extreme price occurrences in the German day-ahead electricity market. 2016, Quantitative Finance 16, 1929–1948. [10.1080/14697688.2016.1211794](https://doi.org/10.1080/14697688.2016.1211794)
- Henzi, Ziegel, Gneiting. Isotonic distributional regression. 2021, JRSS B 83, 963–993. [10.1111/rssb.12450](https://doi.org/10.1111/rssb.12450)
- Hollmann, Müller, Purucker et al. Accurate predictions on small data with a tabular foundation model. 2025, Nature 637, 319–326. [10.1038/s41586-024-08328-6](https://doi.org/10.1038/s41586-024-08328-6)
- Künsch. The jackknife and the bootstrap for general stationary observations; Politis, Romano. The stationary bootstrap. 1989, Annals of Statistics 17, 1217–1241; 1994, JASA 89, 1303–1313. [10.1214/aos/1176347265](https://doi.org/10.1214/aos/1176347265), [10.1080/01621459.1994.10476870](https://doi.org/10.1080/01621459.1994.10476870)
- Lago, Marcjasz, De Schutter, Weron. Forecasting day-ahead electricity prices: a review of state-of-the-art algorithms, best practices and an open-access benchmark. 2021, Applied Energy 293, 116983. [10.1016/j.apenergy.2021.116983](https://doi.org/10.1016/j.apenergy.2021.116983)
- Lahiri, Sheng. Measuring forecast uncertainty by disagreement: the missing link. 2010, J. Applied Econometrics 25, 514–538. [10.1002/jae.1167](https://doi.org/10.1002/jae.1167)
- Lerch, Thorarinsdottir, Ravazzolo, Gneiting. Forecaster's dilemma: extreme events and forecast evaluation. 2017, Statistical Science 32, 106–127. [10.1214/16-sts588](https://doi.org/10.1214/16-sts588), [1512.09244](https://arxiv.org/abs/1512.09244)
- Lipiecki, Weron. Foundation models for electricity price forecasting and battery arbitrage. 2026, arXiv. [2609.00089](https://arxiv.org/abs/2609.00089)
- Loizidis, Venizelou, Kyprianou, Georghiou. Integrating PNN classification and ELM-Bootstrap for enhanced day-ahead negative price forecasting. 2025, Applied Energy 392, 126013. [10.1016/j.apenergy.2025.126013](https://doi.org/10.1016/j.apenergy.2025.126013)
- McNeil, Frey. Estimation of tail-related risk measures for heteroscedastic financial time series: an extreme value approach. 2000, J. Empirical Finance 7, 271–300. [10.1016/S0927-5398(00)00012-8](https://doi.org/10.1016/S0927-5398%2800%2900012-8)
- Pan, Aziz Ezzat. Evaluating time series foundation models for electricity price forecasting: contamination risk, distributional shifts, and covariate dependence. 2026, ICML workshop. [2607.02623](https://arxiv.org/abs/2607.02623)
- Paraschiv, Hadzi-Mishev, Keles. Extreme value theory for heavy tails in electricity prices. 2016, J. Energy Markets 9, 21–50. [10.21314/jem.2016.141](https://doi.org/10.21314/jem.2016.141)
- Zamudio López, Zareipour, Quashie. Forecasting the occurrence of electricity price spikes: a statistical-economic investigation study. 2024, Forecasting 6, 115–137. [10.3390/forecast6010007](https://doi.org/10.3390/forecast6010007)
- Zareipour, Janjani, Leung, Motamedi et al. Classification of future electricity market prices. 2011, IEEE Trans. Power Systems 26, 165–173. [10.1109/tpwrs.2010.2052116](https://doi.org/10.1109/tpwrs.2010.2052116)
- Zhao, Dong, Li, Wong. A framework for electricity price spike analysis with advanced data mining methods. 2007, IEEE Trans. Power Systems 22, 376–385. [10.1109/tpwrs.2006.889139](https://doi.org/10.1109/tpwrs.2006.889139)
- van den Goorbergh, van Smeden, Timmerman, Van Calster. The harm of class imbalance corrections for risk prediction models. 2022, J. American Medical Informatics Association. [10.1093/jamia/ocac093](https://doi.org/10.1093/jamia/ocac093)

## Appendix A: Reproducibility

- Code, settings and saved predictions are in `research/extreme_prices`. `run_all.sh` repeats every step in order; the random seed is 42 throughout.
- Every run is logged with code version, data hash, seed and period in `results/experiments.jsonl`.
- Choices were committed before the matching 2026 scores: `cbe52a9` for the retrospective setting, `d2bc4e1` for the strict and weather settings. The dates are local git dates, so they are a record, not a proof.
- Chronos-2 runs on a CPU with a fixed revision and reproduces the forecasts of the earlier study to within 3e-5 €/MWh. TabPFN-2 as a classifier ran on an Apple GPU with 2,000 past hours per month.

## Appendix B: Settings chosen on validation

| Event | Setting | Classifier | Direct score |
|---|---|---|---|
| High | B | boosted trees, trained from 2024 | TabPFN-2, scaled |
| High | A, W | logistic regression (L2, C = 1), from 2020 | mix (A), Chronos-2 (W), scaled |
| Negative | A, B, W | logistic regression (L2, C = 0.01), from 2020 | A: mix, forecast − limit. B: mix, range. W: Chronos-2, probability |
| Above 200 €/MWh | B | boosted trees, from 2020 | mix, range |

Rule: among settings within 0.01 of the best average precision, take the simplest. Boosted trees: 200 trees with 7 leaves (above 200 €/MWh: 300 with 15), learning rate 0.03.

## Appendix C: Review

A separate AI agent reviewed the study twice: before 2026 was scored, and after. It is not a human referee. Findings and corrections are in `documentation/REVIEW_LOG.md`.
