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
