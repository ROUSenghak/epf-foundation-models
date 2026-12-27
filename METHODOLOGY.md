# Zero-shot foundation models for day-ahead electricity price forecasting: problem, method and results

*Status: 26 December 2026. The 2026 test has not been scored yet.*

## 1. Problem statement

In the German-Luxembourg day-ahead auction, the 24 hourly prices of day $d$ are set at around noon on day $d-1$.
Wind and solar power make these prices volatile, with both negative values and extreme spikes. The standard forecasting
models, LEAR and deep neural networks (DNN), must be trained and regularly re-trained for each market. Pretrained
*foundation models* need no such training. This leads to the main research question:

> **RQ.** Can pretrained models, without any training on German prices, forecast day-ahead prices more accurately than
> the standard market-specific models?

Three secondary questions follow: how much do external forecasts contribute (RQ1), does fine-tuning help (RQ2), and
does combining two different foundation models help (RQ3)?

**How the question developed.** The project began with RQ1 and RQ2, on Chronos-2 only, with 2024 for validation and 2025 as
the test year. Four hypotheses were written before those runs (see the [README](README.md)); their outcomes are in Section 9.
When fine-tuning brought no clear gain, the study was widened to a second foundation model, TabPFN-2, and to
combinations. Since 2025 results then guided choices, 2025 became a development year and 2026 the final test.

## 2. Notation

| Symbol | Meaning |
|---|---|
| $d$, $h$ | Delivery day and hour, $h = 1, \dots, 24$ |
| $p_{d,h}$ | Day-ahead price (€/MWh) |
| $L_{d,h}$ | Day-ahead forecast of demand (MWh per hour) |
| $R_{d,h}$ | Day-ahead forecast of wind + solar generation (MWh per hour) |
| $\mathbf{p}_d$, $\mathbf{L}_d$, $\mathbf{R}_d$ | The vectors of the 24 hourly values of day $d$ |
| $w_d$ | Day of the week of day $d$ |
| $\hat{p}^{m}_{d,h}$ | Price forecast of model $m$ |
| $\hat{q}^{m,\tau}_{d,h}$ | Forecast of quantile $\tau$ by model $m$ |
| $\mathcal{I}_d$ | Information available for forecasting day $d$ |
| $N$ | Number of days in the test period |

## 3. Forecasting task

For each day $d$, a model $f_m$ with parameters $\theta_m$ maps the available information to 24 price forecasts:

$$
\hat{\mathbf{p}}^{m}_d = f_m(\mathcal{I}_d ; \theta_m)
$$

$$
\mathcal{I}_d = \lbrace \mathbf{p}_s : s \le d-1 \rbrace \cup \lbrace \mathbf{L}_s, \mathbf{R}_s, w_s : s \le d \rbrace
$$

The price $\mathbf{p}_d$ is never part of $\mathcal{I}_d$. The models differ in what $\theta_m$ depends on:

- **Market-specific models** (LEAR, DNN): $\theta_m$ is estimated on past German prices and re-estimated over time.
- **Zero-shot models** (Chronos-2, TabPFN-2): $\theta_m$ is fixed in advance. German data enters only as input context.
- **Fine-tuned models:** $\theta_m$ starts from the pretrained values and is updated on German data.

## 4. Data

Hourly data from SMARD, the platform of the German regulator, from 1 October 2018 to 26 December 2026: 3,008 days or
72,192 hours. Days with a clock change are normalised to 24 hours.

| Year | Days | Mean price | Std. dev. | Min | Max | Negative hours | Role |
|---|---|---|---|---|---|---|---|
| 2018 (Oct–Dec) | 92 | 52.6 | 18.6 | -19.4 | 128.3 | 27 | History |
| 2019 | 365 | 37.7 | 15.5 | -90.0 | 121.5 | 210 | History |
| 2020 | 365 | 30.5 | 17.5 | -83.9 | 200.0 | 295 | History |
| 2021 | 365 | 96.8 | 73.7 | -69.0 | 620.0 | 139 | History |
| 2022 | 365 | 235.5 | 142.8 | -19.0 | 871.0 | 69 | History |
| 2023 | 365 | 95.2 | 47.6 | -500.0 | 524.3 | 301 | Choice of DNN settings |
| 2024 | 366 | 78.5 | 52.7 | -135.4 | 936.3 | 457 | Development test |
| 2025 | 365 | 89.3 | 52.1 | -250.3 | 583.4 | 573 | Development test |
| 2026 (to 26 Dec) | 360 | not shown | | | | | **Final test** |

One day, 31 January 2020, is missing from the data.

## 5. Features

**Tabular models (LEAR, DNN, TabPFN-2).** Each day is one row with 240 continuous features:

$$
\mathbf{x}_d = \left[ \mathbf{p}_{d-1}, \mathbf{p}_{d-2}, \mathbf{p}_{d-3}, \mathbf{p}_{d-7}, \mathbf{L}_{d}, \mathbf{L}_{d-1}, \mathbf{L}_{d-7}, \mathbf{R}_{d}, \mathbf{R}_{d-1}, \mathbf{R}_{d-7} \right] \in \mathbb{R}^{240}
$$

The dimension is $4 \times 24 + 3 \times 24 + 3 \times 24 = 240$. The day of the week is added as 7 binary variables
$\mathbf{D}_d$ for LEAR and the DNN (247 inputs), and as one categorical variable $w_d$ for TabPFN-2 (241 inputs).

**Sequence model (Chronos-2).** It receives the hourly series themselves, with a context of $C = 85$ days (2,040 hours):

$$
\mathcal{X}_d = \lbrace (\mathbf{p}_s, \mathbf{L}_s, \mathbf{R}_s) \rbrace_{s=d-C}^{d-1} \cup \lbrace \mathbf{L}_d, \mathbf{R}_d \rbrace
$$

It is not given the day of the week.

## 6. Models

**Naive.** With lag $\ell(d) = 7$ if day $d$ is a Monday, Saturday or Sunday, and $\ell(d) = 1$ otherwise:

$$
\hat{p}^{\text{naive}}_{d,h} = p_{d-\ell(d),h}
$$

**LEAR.** Inputs and prices are first transformed to limit the effect of spikes, where $\text{MAD}$ is the median absolute
deviation multiplied by 1.4826, computed on the training window:

$$
z = \text{arcsinh} \left( \frac{x - \text{median}(x)}{\text{MAD}(x)} \right)
$$

Let $\tilde{\mathbf{x}}_d$ be the transformed features plus $\mathbf{D}_d$, and $\tilde{p}_{d,h}$ the transformed price. For each hour $h$, a
LASSO regression is fitted on the last $W$ days before the re-training day $t$:

$$
(\hat{b}_h, \hat{\boldsymbol{\beta}}_h) = \arg\min_{b, \boldsymbol{\beta}} \frac{1}{2W} \sum_{s=t-W}^{t-1} \left( \tilde{p}_{s,h} - b - \boldsymbol{\beta}^{\top} \tilde{\mathbf{x}}_s \right)^2 + \lambda_h \lVert \boldsymbol{\beta} \rVert_1
$$

The penalty $\lambda_h$ is chosen by the Akaike information criterion. The two short windows have fewer days than inputs, so the
noise variance that this criterion needs cannot be estimated there; the variance of the target is used instead. Forecasts are transformed back to prices and averaged
over four windows:

$$
\hat{p}^{\text{LEAR}}_{d,h} = \frac{1}{4} \sum_{W \in \mathcal{W}} \hat{p}^{(W)}_{d,h}, \qquad \mathcal{W} = \lbrace 56, 84, 1092, 1456 \rbrace
$$

**DNN.** A network with two hidden layers predicts all 24 hours at once from the scaled inputs $\mathbf{u}_d$, which include $\mathbf{D}_d$:

$$
\hat{\mathbf{z}}_d = \mathbf{A}_3 g(\mathbf{A}_2 g(\mathbf{A}_1 \mathbf{u}_d + \mathbf{a}_1) + \mathbf{a}_2) + \mathbf{a}_3
$$

The scaling, either the transformation above or a plain standardisation, is one of the settings chosen on 2023. All 4 selected
networks standardise the inputs, and 3 of them also standardise the prices.

It minimises the absolute error on the last 1,456 days, with early stopping on a random 20% of the weeks. Dropout, and in
some networks batch normalisation, is applied in the hidden layers. The forecast is the average of 4 networks, the best
of 48 random settings on 2023.

**Chronos-2 (zero-shot).** A pretrained Transformer returns the quantiles of all 24 hours in one pass. The point forecast
is the median:

$$
\hat{q}^{\text{C},\tau}_{d,h} = F_{\theta_0}(\mathcal{X}_d)_{h,\tau}, \qquad \hat{p}^{\text{C}}_{d,h} = \hat{q}^{\text{C},0.5}_{d,h}
$$

**TabPFN-2 (zero-shot).** A pretrained Transformer for tables. For each hour, it reads the last $K = 1{,}449$ days as
examples and outputs a predictive distribution for the new day, without updating its parameters $\phi_0$:

$$
\pi_{\phi_0} \left( p_{d,h} \mid (\mathbf{x}_d, w_d), \lbrace (\mathbf{x}_s, w_s, p_{s,h}) \rbrace_{s=t-K}^{t-1} \right)
$$

The point forecast $\hat{p}^{\text{T}}_{d,h}$ is again the median.

**Mix (final choice).** The equal-weight average of the two foundation models:

$$
\hat{p}^{\text{mix}}_{d,h} = \frac{1}{2} \left( \hat{p}^{\text{C}}_{d,h} + \hat{p}^{\text{T}}_{d,h} \right)
$$

**Fine-tuned Chronos-2.** LoRA keeps the pretrained weight matrices $\mathbf{W}_0$ fixed and learns a low-rank correction, with
rank $r = 8$ and $\alpha = 16$:

$$
\mathbf{W} = \mathbf{W}_0 + \frac{\alpha}{r} \mathbf{B} \mathbf{A}
$$

Training uses the last 3, 12 or 48 months of data and a learning rate of $10^{-5}$. The number of steps is chosen on 2024.
The model is then re-trained on the months up to the end of 2024 and tested on 2025.

## 7. Pipeline

```text
 1. DATA        SMARD: prices, demand forecast, wind + solar forecast
                  |
 2. CLEANING    local time, 24 hours per day
                  |
 3. FEATURES    table x_d (LEAR, DNN, TabPFN-2)  |  hourly series X_d (Chronos-2)
                  |
 4. FORECAST    walk-forward: for each day d, use only the information I_d
                  |
 5. MIX         average of Chronos-2 and TabPFN-2
                  |
 6. EVALUATION  error, significance tests, extreme prices, battery value
                  |
 7. DECISION    choose on 2024 and 2025  ->  publish the rules  ->  score 2026 once
```

**Walk-forward evaluation.** Parameters or context are renewed every 7 days. For a block of days starting at day $t$, only
prices up to day $t-1$ are used for training or as TabPFN-2 examples. The inputs $\mathbf{x}_d$ and $\mathcal{X}_d$ are still updated every
day. A version of LEAR re-trained every day is added as a check for 2026.

## 8. Evaluation

**Accuracy.** The main measure is the mean absolute error, also reported relative to the naive forecast:

$$
\text{MAE}_m = \frac{1}{24N} \sum_{d=1}^{N} \sum_{h=1}^{24} \left| p_{d,h} - \hat{p}^{m}_{d,h} \right|, \qquad \text{rMAE}_m = \frac{\text{MAE}_m}{\text{MAE}_{\text{naive}}}
$$

**Uncertainty.** The quantile forecasts at $\tau = 0.1, \dots, 0.9$ are scored with the pinball loss. The interval between the 10%
and 90% quantiles should contain the real price 80% of the time.

$$
\rho_{\tau}(p, \hat{q}) = \max \left( \tau (p - \hat{q}), (\tau - 1)(p - \hat{q}) \right)
$$

**Significance.** To test whether model $A$ is better than model $B$, define the daily loss difference:

$$
\Delta_d = \sum_{h=1}^{24} \left| p_{d,h} - \hat{p}^{B}_{d,h} \right| - \sum_{h=1}^{24} \left| p_{d,h} - \hat{p}^{A}_{d,h} \right|
$$

The one-sided Diebold-Mariano test, with sample mean $\bar{\Delta}$ and standard deviation $\hat{\sigma}_{\Delta}$, is:

$$
H_0 : \mathbb{E}[\Delta_d] \le 0 \quad \text{against} \quad H_1 : \mathbb{E}[\Delta_d] > 0, \qquad \text{DM} = \frac{\sqrt{N} \bar{\Delta}}{\hat{\sigma}_{\Delta}}
$$

Errors on neighbouring days are related, so a 95% confidence interval is also computed by resampling blocks of 7 days
(4,000 repetitions).

**Decision rule.** Model $A$ beats model $B$ only if all three conditions hold: a lower MAE, $p < 0.05$ in the
Diebold-Mariano test, and a confidence interval entirely above zero.

**Economic value.** A battery of 1 MW and 2 MWh with efficiency $\eta = 0.9$ charges in the 2 hours with the lowest forecast price
($\mathcal{C}^m_d$) and discharges in the 2 hours with the highest ($\mathcal{D}^m_d$). The capture rate divides its profit by the profit
$\Pi^{\ast}$ obtained by choosing the hours with the real prices:

$$
\text{CR}_m = \frac{\Pi_m}{\Pi^{\ast}}, \qquad \Pi_m = \sum_{d=1}^{N} \left( \eta \sum_{h \in \mathcal{D}^m_d} p_{d,h} - \sum_{h \in \mathcal{C}^m_d} p_{d,h} \right)
$$

## 9. Results on the development years

| Model | MAE 2024 | rMAE 2024 | MAE 2025 | rMAE 2025 |
|---|---|---|---|---|
| Naive | 27.30 | 1.000 | 27.46 | 1.000 |
| DNN | 13.03 | 0.477 | 12.36 | 0.450 |
| LEAR | 12.37 | 0.453 | 12.42 | 0.452 |
| Chronos-2 | 10.82 | 0.396 | 10.84 | 0.395 |
| TabPFN-2 | 10.50 | 0.385 | 9.77 | 0.356 |
| **Mix** | **9.97** | **0.365** | **9.66** | **0.352** |

Average gain in MAE, with its 95% confidence interval:

| Comparison | 2024 | 2025 | Conclusion |
|---|---|---|---|
| Mix beats LEAR | 2.40 [2.02, 2.90] | 2.77 [2.23, 3.28] | Yes, both years |
| TabPFN-2 beats LEAR | 1.87 [1.43, 2.40] | 2.66 [2.10, 3.22] | Yes, both years |
| Chronos-2 beats LEAR | 1.55 [1.09, 2.11] | 1.59 [1.02, 2.09] | Yes, both years |
| Mix beats DNN | 3.06 [2.34, 4.08] | 2.70 [2.27, 3.08] | Yes, both years |
| Mix beats Chronos-2 | 0.85 [0.56, 1.14] | 1.18 [0.96, 1.41] | Yes, both years |
| LEAR beats DNN | 0.66 [-0.18, 1.50] | -0.07 [-0.56, 0.40] | No clear difference |
| Mix beats TabPFN-2 | 0.53 [0.29, 0.82] | 0.11 [-0.12, 0.36] | Only 2024 |
| TabPFN-2 beats Chronos-2 | 0.32 [-0.23, 0.81] | 1.07 [0.62, 1.51] | Only 2025 |

**Answers so far**

- **RQ (accuracy):** yes on both development years. The mix has an MAE 19% (2024) and 22% (2025) below LEAR.
- **RQ1 (external forecasts):** without $L$ and $R$, the 2025 MAE of Chronos-2 is 17.58 instead of 10.84. They reduce it by 38%.
- **RQ2 (fine-tuning):** no significant gain. The 2025 MAE is 11.30, 10.77 and 10.87 with 3, 12 and 48 months, against
  10.84 without. Three months is significantly worse.
- **RQ3 (combination):** promising but not proven, since the gain over TabPFN-2 alone is clear only in 2024.

**Outcome of the original hypotheses** (Chronos-2, tested on 2025)

| Hypothesis, written before the runs | Outcome |
|---|---|
| H1. External forecasts improve zero-shot Chronos-2, most in hours with high wind and solar | **Supported.** The error falls by 45% in those hours (23.63 to 13.04) and by 36% in the others (15.95 to 10.25) |
| H2. With them, zero-shot Chronos-2 is within about 5% of LEAR | **Supported, and exceeded.** It is 13% better than LEAR |
| H3. Fine-tuning on 3 months does not help or hurts; 4 years helps a little | **Half supported.** 3 months hurts, but 4 years brings no gain (10.87 against 10.84) |
| H4. Forecasts react to wind and solar in the right direction, and fine-tuning improves this | **Not tested yet** |

"High wind and solar" means above the 80th percentile of 2024, as fixed in advance. The planned calibration check also
passes: on normal hours, the 80% range of zero-shot Chronos-2 contains the price 77% of the time (target 75–85%).

**Checks of the design choices** (MAE 2024 / 2025)

| Choice | Alternatives tested | Finding |
|---|---|---|
| Context $C = 85$ days: 10.82 / 10.84 | 28 days: 11.25 / 11.33; 170 days: 10.78 / 10.88; 340 days: 10.85 / 10.94 | A shorter context hurts, a longer one brings no clear gain |
| Equal weights: 9.97 / 9.66 | Weight tuned on the other year: 10.03 / 9.60 | No reliable gain from tuning |
| No fuel prices in Chronos-2 | Gas, coal and CO2 prices known on day $d-2$ added: 11.44 / 11.30 | They make it worse |
| LEAR as the average of 4 windows: 12.37 / 12.42 | One 728-day window: 14.75 (weekly) / 12.22 (daily) | Far better in 2024, slightly worse in 2025. The mix beats both versions |

The context-length and weight checks were run on 26 December 2026, shortly after the rules for 2026 were published. They used
only 2024 and 2025 and changed no setting.

## 10. Final test

These choices were made using 2024 and 2025, so the scores above may be optimistic. The final choice and the decision
rule were therefore published in [TEST_PLAN_2026.md](TEST_PLAN_2026.md) before any 2026 score was computed. The main
hypothesis is:

$$
H_1 : \text{MAE}_{\text{mix}} < \text{MAE}_{\text{LEAR}} \quad \text{on 2026}
$$

The test is scored once, and the result is published whatever it is.

## 11. Limitations

1. SMARD publishes $\mathbf{R}_d$ at about 18:00 on day $d-1$, after the auction. All models except the naive one use it, so
   real-world errors would be clearly higher. For Chronos-2 in 2026, the MAE is 24.2 without this forecast and 18.2 with weather forecasts
   archived before the auction, against 15.0 €/MWh here (61% and 21% higher; see [the extension](research/extreme_prices/documentation/RESULTS.md)).
   The average of both models was not tested this way.
2. LEAR and the DNN are re-trained weekly, while the best-practice guide [1] asks for daily re-training. For one LEAR version
   (728 days, 2025) the difference was small: 12.27 weekly against 12.22 daily.
3. The DNN is a lighter version of the published one: fewer settings tried and no selection of inputs.
4. Fine-tuning was tested with one method, one learning rate and one random seed, on 2025 only. The number of steps was chosen on Mondays only.
5. Fuel prices were not tested in TabPFN-2.
6. The pretraining data of Chronos-2 may include 2024 prices. This cannot affect 2026.
7. Only one market is studied.

## References

1. Lago, Marcjasz, De Schutter, Weron (2021). *Forecasting day-ahead electricity prices: A review of state-of-the-art
   algorithms, best practices and an open-access benchmark.* [arXiv:2008.08004](https://arxiv.org/abs/2008.08004)
2. Lipiecki, Weron (2026). *Foundation models for electricity price forecasting and battery arbitrage.*
   [arXiv:2609.00089](https://arxiv.org/abs/2609.00089)
3. Wang, Hyndman, Li, Kang (2022). *Forecast combinations: an over 50-year review.*
   [arXiv:2205.04216](https://arxiv.org/abs/2205.04216)

Built with PriorLabs-TabPFN.
