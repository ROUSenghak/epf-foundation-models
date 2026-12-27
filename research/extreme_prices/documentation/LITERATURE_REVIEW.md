# Literature review

*Searches run on 27 December 2026.* Question of the project: can an extreme hour of the German-Luxembourg (DE-LU) day-ahead
auction be detected the day before, and do foundation models or extreme value theory (EVT) help?

Contents: [1 How it was done](#1-how-the-review-was-done) · [2 Closest papers in detail](#2-the-closest-papers-in-detail) ·
[3 Themes](#3-themes) · [4 Has this been done already?](#4-has-this-been-done-already) ·
[5 Defensible contributions](#5-defensible-contributions) · [6 Design recommendations](#6-design-recommendations) ·
[7 Bibliography](#7-bibliography) · [8 Not verified or left out](#8-not-verified-or-left-out)

## 1. How the review was done

Sources: arXiv API, Crossref, OpenAlex, Semantic Scholar, RePEc, publisher pages and web search. Every reference in section 7 was
opened or resolved in at least one of them. The search was structured by theme, but it was not a systematic review with a
fixed protocol: "we found no study" means "not found with these searches", not "does not exist".

| Level | Meaning |
|---|---|
| **V-full** | Full text read, or a large part of it |
| **V-part** | Abstract read, plus targeted passages or tables of the full text (keyword search in the PDF text) |
| **V-abs** | Abstract or abstract page read |
| **V-meta** | Only the bibliographic record was confirmed; nothing is claimed about the content beyond what another verified paper says |

Numbers are quoted only where they were seen in the source. Many 2026 papers are preprints and are marked as such. Numbers in
brackets, such as [5], refer to section 7.

## 2. The closest papers in detail

### [1] Lipiecki & Weron (2026), foundation models and battery arbitrage – preprint, V-full

- **Objective:** can zero-shot foundation models replace price-specific models?
- **Data and test:** Germany, Poland, Spain; five test years, 2021–2025. Load and renewable forecasts plus carbon, gas, oil and coal prices.
- **Method:** nine variants of five families (Chronos-2, Moirai-2, TimesFM-2.5, TabPFN, Mitra) against LEAR with conformal prediction and a distributional neural network (DDNN).
- **Evaluation:** MAE, RMSE, CRPS, multivariate test of conditional predictive ability on daily losses, battery profit.
- **Results, Germany:** MAE 12.62 for TabPFN-2, 14.58 for DDNN, 15.93 for LEAR, 16.13 for Chronos-2. Only the TabPFN family beats the benchmarks in all three markets. For cautious trading rules the DDNN earns more.
- **Limitations:** one battery, one family of trading rules; the authors cannot exclude that models pretrained on real series saw the test period. No analysis of spikes, negative prices or event probabilities was found in the text.
- **Relevance:** same two models and the same market. It fixes the baseline; it leaves the extremes open.

### [2] Agrawal & O'Sullivan (2026), tail reliability in Great Britain – preprint, V-part

- **Objective:** does a good average score mean reliable intervals in expensive hours?
- **Data and test:** hourly GB day-ahead prices; 2025 held out (8,759 hours); inputs limited to what is known before the auction.
- **Method:** linear quantile regression, quantile regression forest (QRF), LEAR with quantile regression averaging (QRA), LSTM; then conformal recalibration against QRA combination.
- **Results:** the 90% interval of LEAR-QRA covers 0.893 of all hours but only 0.06 of the hours above 200 GBP/MWh. LSTM: 0.12, QRF: 0.71. Rolling conformal recalibration raises the LSTM only from 0.12 to 0.19. Combining the models gives 0.65 at the same interval width.
- **Limitations:** 52 hours above 200 GBP/MWh; one year; coverage conditional on the realised price is a diagnostic, not a proper score (the authors cite [44]).
- **Relevance:** the closest study of tails. No foundation models, no event classifier, no EVT.

### [3] Zamudio López, Zareipour & Quashie (2024), spike classification against regression – peer-reviewed, V-part (read through a page summary)

- **Data and test:** Alberta pool price, one hour ahead, test 2019–2022.
- **Events:** fixed limits of 100, 200, 300, 400 CAD/MWh and variable limits (mean plus one or two standard deviations of the last month).
- **Method:** XGBoost and rule classifiers tuned for recall, precision or F1, against LEAR whose price forecast is simply compared with the limit.
- **Results:** no model wins every metric. The thresholded LEAR forecast has the highest precision in most cases and the **best economic result** for both kinds of limits.
- **Limitations:** cut-off probabilities were not varied; no probability scores; one market with a price cap; not day-ahead.
- **Relevance:** the direct precedent for our first question, and it favours the simple baseline.

### [4] Pan & Aziz Ezzat (2026), contamination and spikes – workshop paper (ICML 2026 workshop), V-part

- **Data:** two price data sets: a 2014 competition set and new 2025 data. According to the authors, the public information on Chronos-2 and TimesFM-2.5 dates their real pretraining data before that 2025 period.
- **Method:** Chronos-2, TimesFM-2.5, TOTO, TabPFN-TS, with and without covariates, against statistical, deep and price-specific models. Pinball loss at tail quantiles 0.01–0.05 and 0.95–0.99.
- **Results:** in spike hours (outside the central 90% of the test prices) the MAE of Chronos-2 with covariates rises from 3.71 to 7.69 and that of TabPFN-TS from 4.07 to 8.58. An ensemble of Chronos-2 and a price-specific model has the lowest MAE in both groups. Covariates help Chronos-2 and TabPFN-TS significantly.
- **Limitations:** spikes are defined on the test set; error by regime only, no event detection.
- **Relevance:** shows that these models get about twice as bad in extremes, and that diversity between model families helps.

### [5] Hagfors et al. (2016), extreme prices in Germany – peer-reviewed, V-part

- **Objective:** probability of extreme prices from demand, wind, solar, plant availability and fuel prices.
- **Events:** negative = below 0; high = top 1% of the sample (79.2 €/MWh). 387 high (1.00%) and 177 negative hours (0.46%).
- **Method:** one logit per trading hour.
- **Results:** high and negative prices have different drivers. Negative prices came mostly at night with low demand and strong wind.
- **Limitations:** too few events for a normal out-of-sample test, so neighbouring hours were used as "test" data. The limit is computed on the full sample.
- **Relevance:** same market and question, ten years earlier. The night pattern belongs to a market with much less solar power and must be re-checked.

### [6] Lin et al. (2026), language models for spike onset in Australia – preprint, V-part

- **Data and test:** five Australian regions, onset of prices above 600 AUD/MWh, 60 minutes and 24 hours ahead; frozen protocol, one-time holdout August–October 2026.
- **Results:** no established gain from text. Part of an apparent gain came from recalibration, not from new information. The 24-hour base rate fell from 14.0% in development to 1.56% in the holdout, which had 5 onsets on 3 days.
- **Relevance:** the best methodological template: Brier score with decomposition, a refitted control model for every added feature group, block bootstrap over three-day blocks, a smallest effect of interest, and an honest inconclusive verdict.

### [7] Wessel & Allen (2026), recalibration for events of interest – preprint, V-part

- **Data:** German day-ahead prices 2015–2020 and a DDNN forecast (evaluated 2019–2020), rolling window of 182 days.
- **Method:** recalibrate separately inside regions such as "price below 0", then rescale the regions so that event probabilities match frequencies.
- **Results:** all methods look calibrated overall. The calibration error for negative prices falls from 0.061 to 0.005, while the CRPS moves from 2.65 to 2.70.
- **Limitations:** negative prices were 1.9% of hours; two test years; no high-price event.
- **Relevance:** the closest work on calibrated negative-price forecasts in this market.

### [8] Stathakis, Papadimitriou & Gogas (2021), EVT and classification in Germany – peer-reviewed, V-part

- **Data and test:** German *intraday* prices; out-of-sample January–June 2014 (4,080 hours, 17 windows).
- **Events:** beyond the 95% tail quantile of a generalised Pareto distribution (GPD) fitted to AR-EGARCH residuals; 2.6% positive and 5.6% negative.
- **Results:** average share found by a support vector machine: 0.75 (positive), 0.74 (negative); XGBoost: 0.19 and 0.10.
- **Limitations:** EVT defines the event, it does not produce the forecast. No probability scores. The poor XGBoost result may reflect a fixed cut-off (our reading).
- **Relevance:** the only study found that joins EVT and machine-learning classification for German prices.

### [9] and [10] Two smaller classification studies

- **[9] Alghumayjan, Yi & Xu (2026)** – preprint, V-part. Texas, real-time prices, "spike day" = daily price standard deviation above its 95% quantile. A prompted language model is comparable to XGBoost and SVM (best F1 per model 0.31–0.35). The 2024 test has only **9 spike days**, and the text does not say that the PR- and ROC-optimal cut-offs were chosen on separate data, so the ranking is fragile.
- **[10] Loizidis et al. (2025)** – peer-reviewed, V-abs. German day-ahead prices 2020–2023. A probabilistic neural network with misclassification costs flags negative days, then the lower bound of a bootstrap interval is used as the price. Reported better than SVM, XGBoost and LSTM classifiers. No thresholded state-of-the-art price forecast is mentioned as a baseline in the abstract.

## 3. Themes

### 3.1 Electricity price forecasting

Weron [11] reviewed the field and asked for common data sets, common error measures and significance tests. Lago et al. [12] turned
this into practice: LEAR and DNN as open benchmarks, and a checklist that asks for at least one full test year, daily recalibration,
relative MAE, formal tests and several markets. Our single market and monthly classifier re-fits deviate from it. Uniejewski [13] shows on 2015–2024 data that variance-stabilising transformations cut LEAR errors by up to 14.6%, so how
extreme prices are scaled before fitting is not a detail.

### 3.2 Price spikes and extreme-price probabilities

The older literature is mostly Australian or Canadian, close to real time, and often in-sample or on short tests.

- Zhao et al. [14] and Zareipour et al. [15] already framed the task as classification with support vector machines; [15] argues that many users need price classes, not exact prices.
- Christensen et al. [16, 17] and Eichler et al. [18] show that spikes **persist**: past spikes help to predict the next one. Models without this memory are weak benchmarks.
- Liu et al. [19] forecast the probability of extremely low and high Australian day-ahead prices with a logistic regression on lagged prices, load, reserve capacity and the renewable share.
- Fragkioudaki et al. [20] used decision trees on several European day-ahead zones.
- The review by Sheybanivaziri et al. [21] concludes that definitions, inputs and scores differ so much that results cannot be compared across papers.

### 3.3 Negative prices

Uniejewski & Taylor [22] show, mainly on German data, that the usual quantile regression on a point forecast breaks when that
forecast is negative: lower and upper quantiles can swap places. Letting the coefficients depend on the sign repairs it. Vahedi et al.
[23] report finding 98% of negative-price events in South Australia with a classifier plus regressor, but there negative prices filled
38% of dispatch intervals in the last quarter of 2024, so the event is not rare. In Germany the regulator counted 457 negative hours
in 2024 and 573 in 2025, i.e. 5.2% and 6.5% ([press release](https://www.bundesnetzagentur.de/SharedDocs/Pressemitteilungen/DE/2026/20260105_Smard.html)).
Negative prices are therefore a moderately frequent class today, unlike in [5] or [7].

### 3.4 Rare events: imbalance, calibration and metrics

- **Do not resample.** Van den Goorbergh et al. [24] and Carriero et al. [25] find that over- and undersampling and SMOTE distort probabilities (risk is overestimated) without better discrimination; moving the decision limit does the same job.
- **Precision-recall or ROC?** Saito & Rehmsmeier [26] recommend precision-recall plots for imbalanced data. McDermott et al. [27] show that AUPRC is *not* generally better under imbalance and that it favours subgroups with many positives. Both belong in the report, with the use case as the argument for the main one.
- **Calibration.** Boosted trees give distorted probabilities that Platt or isotonic calibration repairs [28]. CORP reliability diagrams [29] avoid arbitrary bins and decompose the Brier score.

### 3.5 Extreme value theory

The basis is the peaks-over-threshold method: excesses over a high limit follow a GPD [30, 31, 32]. McNeil & Frey [33] apply it to
the residuals of a volatility model, so the tail moves with current conditions. Byström [34] (Nord Pool) and Paraschiv et al. [35]
(German hourly prices) use exactly this AR-GARCH-GPD recipe on price *changes* and report good extreme quantiles. Extremes come in
clusters; Ferro & Segers [36] estimate the extremal index and decluster automatically.

Newer work lets the tail depend on covariates (gradient-boosted GPD, [37]). Ni et al. [38] combine a generalised extreme value
distribution with deep probabilistic price forecasts and a calibration step. We found **no** study that puts a GPD tail on the residuals
of LEAR, Chronos-2 or TabPFN for day-ahead prices, and none of the EVT price papers read here compares against a plain empirical
residual tail with a proper score.

### 3.6 Regimes and mixtures

Markov switching models describe spot prices well [39], and Kosater & Mosler [40] found better forecasts than a linear autoregression
for daily German prices, against a benchmark that is weak by today's standard. Recent German evidence is more sober:

- Hellbusch et al. [41]: a smooth transition model driven by residual load and gas prices reaches accuracy *comparable* to leading benchmarks. Its gain is interpretability.
- Das & Schlüter [42]: a regime-aware neural process is compared with DNN and LEAR in battery problems; LEAR often gives the higher profit.
- Serafin & Nitka [43]: choosing *similar past days* for calibration improves accuracy by up to 10% in Germany, Spain and New England. This is a cheap alternative to explicit regimes.

### 3.7 Judging forecasts of extremes

Lerch et al. [44] name the central trap, the *forecaster's dilemma*: scoring only the hours in which an extreme occurred punishes honest
forecasts and rewards permanent alarm. Remedies are scores over **all** hours: Brier or log score of the event, or the
threshold-weighted CRPS [45]. Two warnings: [44] finds little extra test power from weighting, and Taillardat et al. [46] argue that
expected scores alone cannot settle quality in the extremes. Allen et al. [47] offer tail calibration as a diagnostic, linked to the
peaks-over-threshold model. For comparing models: Diebold & Mariano [48], Giacomini & White [49], and block bootstraps [50].

### 3.8 Probabilistic price forecasts, postprocessing and conformal prediction

QRA [51] turns several point forecasts into quantiles. Isotonic distributional regression (IDR, [52]) needs no tuning and is recommended by
its authors as a generic benchmark; Lipiecki et al. [53] find that it adds the most to a combination that beats the DDNN [54] in
Germany and Spain. Lettner et al. [55] warn that common training objectives favour sharpness over calibration.

Conformal prediction was brought to prices by Kath & Ziel [56], made adaptive for drifting series by Zaffran et al. [57] and
applied to day-ahead and balancing prices by O'Connor et al. [58]. It guarantees *average* coverage. It does not say when a spike is
likely, which [2] shows directly.

### 3.9 Foundation models

| Model | What matters here |
|---|---|
| Chronos-2 [59] | Accepts covariates; outputs **21 quantiles including 0.01 and 0.99**. The report uses German day-ahead prices as an example task |
| TabPFN-2 [60], TabPFN-TS [61] | Trained on synthetic data only; outputs a full discretised distribution, so any quantile or P(price > u) can be read off |
| TimesFM [62], Moirai [63] | Weaker than price-specific models in Germany in [1] |

On prices: Hornek et al. [64] found no model significantly better than a simple seasonal decomposition in 2024 (without covariates).
Lettner et al. [65] found that fine-tuned models win in DE-LU, but a much smaller network closes most of the gap. Bui et al. [66]
(Belgium) found Chronos-2 with covariates best on average, 5% better than an ensemble of LEAR and DNN, but the lead shrinks in the extremes:
the MAE is 21.28 against 21.8 in the top price decile and 19.36 against 19.17 in the lowest, about twice its error in the middle
decile (9.08). Combining both is best in the two outer deciles (20.86 and 18.84). Berthelier et al. [67] find in controlled tests that TabPFN-TS uses covariates better than Chronos-2, one
reason to expect the two to disagree. Decker & Tresp [68] show that pooled coverage hides systematic miscalibration of these models.
Fan et al. [69] adapt Chronos-2 with a gate driven by reserve tightness, the nearest foundation-model version of regime awareness.

### 3.10 Disagreement as a warning signal

Economics has studied this for decades. Lahiri & Sheng [70] show that uncertainty = disagreement + variance of *common* shocks, so
disagreement is a reliable proxy only in stable times and at short horizons. Boero et al. [71] separate the two with survey data.
In weather forecasting, Whitaker & Loughe [72] show that even a perfect ensemble need not have a high correlation between spread and
error, and that spread is most useful when it is itself extreme. In machine learning, deep ensembles [73] use the spread between
members, but Abe et al. [74] find that ensemble diversity adds little to uncertainty on unfamiliar data beyond what a better single model gives.

For our case: two models with the same missing input (an outage, a cold spell) will be wrong *together*, and disagreement stays low.
We found no study of disagreement between foundation models as a predictor of extreme prices.

### 3.11 Predicting forecast failure

Selective prediction lets a model abstain when its risk is high (Geifman & El-Yaniv [75]). For time series, Inácio et al. [76] predict
the *percentile* of the forecast error from features of recent lags instead of relying on interval width; Stradiotti et al. [77] treat
abstention over a whole multi-hour forecast. No application to electricity prices was found.

### 3.12 Economic value

Quantile-based battery rules come from Uniejewski [78]. Maciejowska et al. [79] evaluate 192 German forecasts: MAE and RMSE correlate only weakly
with profit (about 0.20 in absolute value for the full pool and the first battery), measures of the daily shape about 0.80. Lipiecki et al. [80] gain up to 10.4% profit by forecasting price
spreads, also with TabPFN. Hirsch & Ziel [81] prove that quantile-based battery profit is **not a proper score** (distorted
forecasts can earn more) and that a one-hour battery separates forecasts poorly.

## 4. Has this been done already?

| Question | Closest prior work | What differs here |
|---|---|---|
| Is an extreme hour detectable the day before? | Yes, for other periods and markets: [5] and [10] in Germany, [19] in Australia, [20] in Europe | Period 2024–2026, true out-of-sample test, moving threshold, strict pre-auction setting |
| Do classifiers beat a thresholded forecast? | [3] in Alberta: the thresholded LEAR forecast was best economically | Day-ahead auction, probability scores, much stronger base forecasts. A replication under other conditions |
| Do quantile width and Chronos-2/TabPFN-2 disagreement help? | None for prices. Theory: [70, 72, 74]. Combination gains: [2, 4, 66] | Appears new as a test. A null result is plausible |
| Does EVT improve tail probabilities? | [34, 35] fit GPD tails to filtered German and Nordic price changes; [38] combines EVT with deep forecasts; [8] uses EVT to define spikes | Residuals of modern forecasts, compared with an empirical tail and scored with a proper score |
| Does regime-aware forecasting help? | [40] yes, against a weak benchmark; [41, 42] roughly level with strong ones; [69] for Chronos-2 | Weights between existing forecasts depend on the regime. Modest novelty |
| Can forecast failure be predicted? | [76, 77] in general; [49] asks which forecast will be better | Application to prices appears new |
| Is there battery value? | Well covered: [1, 78, 79, 80, 81] | Only the added value of an alarm or regime switch is open |

## 5. Defensible contributions

Ordered from the safest to the most exposed to criticism.

1. **A replication under harder conditions.** The classifier-versus-forecast question of [3], in the DE-LU auction, with strong zero-shot forecasts and proper scores. Useful whichever side wins.
2. **A test of information timing.** Detection with and without inputs published after the auction. [2] enforces a pre-auction boundary for GB; [1] uses the day-ahead renewable forecast, and we found no discussion of its publication time in the text.
3. **A first test of foundation-model width and disagreement as alarm signals**, with the correct control (same classifier without them). Claim "we found no earlier test", not "first ever".
4. **EVT against the empirical tail on modern forecast residuals**, scored properly. A negative result would qualify [34, 35].
5. **Predicting failures of a price forecast** against the obvious baseline, its own interval width.

Not defensible as new: comparing foundation models on German prices [1, 64, 65], showing that they get worse in extremes [4, 66],
battery arbitrage with their forecasts [1, 80], classification of price spikes in general [3, 14, 15].

Limits to state openly: one market, few independent episodes, and a test year whose forecast errors were already known.
Pretraining contamination of Chronos-2 is a concern for the years before 2025, much less for 2025 and 2026 [4].

## 6. Design recommendations

Items marked *(inference)* are our conclusion from the cited source, not a statement in it. Decision numbers refer to [DECISIONS.md](DECISIONS.md).

### Would change the design

1. **Save more quantiles.** Only 0.1–0.9 are stored, but Chronos-2 produces 0.01, 0.05, 0.95 and 0.99 [59] and TabPFN-2 a full distribution [60, 61]. Judging "foundation-model uncertainty" for a 1% event with a 90% quantile tests the storage format, not the model *(inference)*. Re-run Chronos-2 with all 21 levels. If TabPFN-2 cannot be re-run, state this limit next to H2.
2. **Do not base the test on average precision alone.** AP depends on the event rate, which differs between events, years and settings, and [27] rejects the usual argument for it. Report AUROC, Brier score and log loss with their decomposition next to it, and never compare AP between "high" and "negative".
3. **Give every added feature group a refitted and equally calibrated control.** In [6] part of the gain came from recalibration, not information. For H2, both models need the same calibration step, and the gain should appear in the resolution part of the Brier score.
4. **Use blocks longer than one day, or show that it does not matter.** Spikes persist [16–18] and [6] uses three-day blocks. A tight period lasting a week is one event, not five. Report 1-, 3- and 7-day blocks and the number of independent episodes, using runs or the intervals estimator [36].
5. **Treat 1 October 2025 as a possible break.** Since that delivery day the coupled auction clears 96 quarter-hours instead of 24 hours ([EPEX SPOT](https://www.epexspot.com/en/news/market-coupling-steering-committee-confirms-go-live-15-minute-mtu-sdac-trading-day-30)). An hourly price is now an aggregate, which dampens peaks *(inference)*. The change falls inside the validation period. Check how SMARD builds the hourly value; we did not verify it.

### Would sharpen the evaluation

6. **Never rank models by their error on extreme hours only** [44]. The MAE on extreme hours in H4 and any coverage "above the limit" must be labelled as description. Decide with all-hour scores: Brier or log loss of the event, or the threshold-weighted CRPS [45] with a limit known in advance.
7. **Make the simple baselines strong.** At least: forecast minus threshold; a logistic regression on that one number; IDR on the point forecast [52, 53]; and a persistence model with yesterday's extremes [16–18]. IDR turns the "threshold a forecast" idea into a calibrated probability without tuning.
8. **Choose limits like the literature, but report several.** Prior work uses the top 1% [5], fixed prices [3, 18] and mean plus standard deviations [3]. [5] finds similar results across limits, while [3] finds that the event count changes a lot. Compute the rolling limit from past data only, unlike [4, 5].
9. **No resampling, calibrate afterwards** (confirms decision 9) [24, 25, 28]. Fit the calibration on a separate, later time block, and check it inside the event region, not only on average [7]. Use CORP diagrams [29].
10. **EVT: fit on filtered residuals, and check the setting where it can matter.** Standardise residuals first [33–35]. Report parameter stability over several cut-offs [32], cluster-robust intervals [36] and tail calibration [47]. The GPD helps only beyond the bulk of the past residuals; if the event limit lies inside them, the empirical tail should do equally well *(inference)*. Test it also at rarer limits, such as 300 €/MWh.
11. **Failure prediction: predict the error percentile, and expect little from width.** Follow [76] and rank errors relative to the current price level. Because spread and error correlate weakly even in theory [72], compare with a volatility baseline, not only with chance.
12. **Regimes: use smooth weights driven by residual load** [41], and include similar-day calibration [43] and the equal-weight mix as competitors. Published gains over strong benchmarks are small.
13. **Battery value is a supporting result.** Profit is not a proper score [81]. Use more than one battery duration (1, 2 and 4 hours), a paired daily bootstrap, and report a measure of the daily shape [79]. A good spike alarm matters only if it changes the chosen hours.
14. **Set a smallest effect of interest before looking** [6], so that "no evidence" can be separated from "evidence of no useful effect".

## 7. Bibliography

Type: **J** journal, **C** peer-reviewed conference, **W** workshop, **P** preprint or working paper.

| # | Reference | Year, venue | Type | Link | Level |
|---|---|---|---|---|---|
| 1 | Lipiecki, Weron. Foundation models for electricity price forecasting and battery arbitrage | 2026, arXiv | P | [2609.00089](https://arxiv.org/abs/2609.00089) | V-full |
| 2 | Agrawal, O'Sullivan. Tail reliability in probabilistic electricity price forecasts | 2026, arXiv | P | [2611.03661](https://arxiv.org/abs/2611.03661) | V-part |
| 3 | Zamudio López, Zareipour, Quashie. Forecasting the occurrence of electricity price spikes: a statistical-economic investigation study | 2024, Forecasting 6, 115–137 | J | [10.3390/forecast6010007](https://doi.org/10.3390/forecast6010007) | V-part |
| 4 | Pan, Aziz Ezzat. Evaluating time series foundation models for electricity price forecasting: contamination risk, distributional shifts, and covariate dependence | 2026, ICML workshop | W | [2607.02623](https://arxiv.org/abs/2607.02623) | V-part |
| 5 | Hagfors, Kamperud, Paraschiv, Prokopczuk et al. Prediction of extreme price occurrences in the German day-ahead electricity market | 2016, Quantitative Finance 16, 1929–1948 | J | [10.1080/14697688.2016.1211794](https://doi.org/10.1080/14697688.2016.1211794) | V-part (working paper) |
| 6 | Lin, Zhu, Lei, Wang, Lu. Large language models for forecasting of electricity price spikes | 2026, arXiv | P | [2611.04354](https://arxiv.org/abs/2611.04354) | V-part |
| 7 | Wessel, Allen. Towards calibrated probabilistic forecasts for events of interest via outcome-conditional recalibration | 2026, arXiv | P | [2610.10076](https://arxiv.org/abs/2610.10076) | V-part |
| 8 | Stathakis, Papadimitriou, Gogas. Forecasting price spikes in electricity markets | 2021, Review of Economic Analysis 13, 65–87 | J | [10.15353/rea.v13i1.1822](https://doi.org/10.15353/rea.v13i1.1822) | V-part |
| 9 | Alghumayjan, Yi, Xu. A few-shot LLM framework for extreme day classification in electricity markets | 2026, arXiv | P | [2602.16735](https://arxiv.org/abs/2602.16735) | V-part |
| 10 | Loizidis, Venizelou, Kyprianou, Georghiou. Integrating PNN classification and ELM-Bootstrap for enhanced day-ahead negative price forecasting | 2025, Applied Energy 392, 126013 | J | [10.1016/j.apenergy.2025.126013](https://doi.org/10.1016/j.apenergy.2025.126013) | V-abs |
| 11 | Weron. Electricity price forecasting: a review of the state-of-the-art with a look into the future | 2014, Int. J. Forecasting 30, 1030–1081 | J | [10.1016/j.ijforecast.2014.08.008](https://doi.org/10.1016/j.ijforecast.2014.08.008) | V-abs |
| 12 | Lago, Marcjasz, De Schutter, Weron. Forecasting day-ahead electricity prices: a review of state-of-the-art algorithms, best practices and an open-access benchmark | 2021, Applied Energy 293, 116983 | J | [10.1016/j.apenergy.2021.116983](https://doi.org/10.1016/j.apenergy.2021.116983) | V-part |
| 13 | Uniejewski. Variance stabilizing transformations for electricity price forecasting in periods of increased volatility | 2026, Electric Power Systems Research 257, 112992 | J | [2511.13603](https://arxiv.org/abs/2511.13603) | V-abs |
| 14 | Zhao, Dong, Li, Wong. A framework for electricity price spike analysis with advanced data mining methods | 2007, IEEE Trans. Power Systems 22, 376–385 | J | [10.1109/tpwrs.2006.889139](https://doi.org/10.1109/tpwrs.2006.889139) | V-abs |
| 15 | Zareipour, Janjani, Leung, Motamedi et al. Classification of future electricity market prices | 2011, IEEE Trans. Power Systems 26, 165–173 | J | [10.1109/tpwrs.2010.2052116](https://doi.org/10.1109/tpwrs.2010.2052116) | V-abs |
| 16 | Christensen, Hurn, Lindsay. It never rains but it pours: modeling the persistence of spikes in electricity prices | 2009, The Energy Journal 30, 25–48 | J | [10.5547/issn0195-6574-ej-vol30-no1-2](https://doi.org/10.5547/issn0195-6574-ej-vol30-no1-2) | V-abs |
| 17 | Christensen, Hurn, Lindsay. Forecasting spikes in electricity prices | 2012, Int. J. Forecasting 28, 400–411 | J | [10.1016/j.ijforecast.2011.02.019](https://doi.org/10.1016/j.ijforecast.2011.02.019) | V-abs |
| 18 | Eichler, Grothe, Manner, Türk. Models for short-term forecasting of spike occurrences in Australian electricity markets | 2014, J. Energy Markets 7, 55–81 | J | [10.21314/jem.2014.104](https://doi.org/10.21314/jem.2014.104) | V-abs |
| 19 | Liu, Bai, Su, Ma et al. Forecasting the occurrence of extreme electricity prices using a multivariate logistic regression model | 2022, Energy 247, 123417 | J | [10.1016/j.energy.2022.123417](https://doi.org/10.1016/j.energy.2022.123417) | V-abs |
| 20 | Fragkioudaki, Marinakis, Cherkaoui. Forecasting price spikes in European day-ahead electricity markets using decision trees | 2015, EEM conference | C | [10.1109/eem.2015.7216672](https://doi.org/10.1109/eem.2015.7216672) | V-abs |
| 21 | Sheybanivaziri, Le Dréau, Kazmi. Forecasting price spikes in day-ahead electricity markets: techniques, challenges, and the road ahead | 2024, NHH discussion paper 2024/1 | P | [RePEc](https://ideas.repec.org/p/hhs/nhhfms/2024_001.html) | V-abs |
| 22 | Uniejewski, Taylor. Quantile regression postprocessing with negative electricity price forecasts | 2027, Energy Economics 165, 109722 | J | [10.1016/j.eneco.2026.109722](https://doi.org/10.1016/j.eneco.2026.109722), [2610.35885](https://arxiv.org/abs/2610.35885) | V-part |
| 23 | Vahedi, Jolfaei, Rehman, Mahmud. A hybrid classification-regression method for forecasting negative electricity prices | 2026, IEEE ICCE | C | [10.1109/icce67443.2026.11449799](https://doi.org/10.1109/icce67443.2026.11449799) | V-abs |
| 24 | van den Goorbergh, van Smeden, Timmerman, Van Calster. The harm of class imbalance corrections for risk prediction models | 2022, J. American Medical Informatics Association | J | [10.1093/jamia/ocac093](https://doi.org/10.1093/jamia/ocac093) | V-abs |
| 25 | Carriero, Luijken, de Hond, Moons et al. The harms of class imbalance corrections for machine learning based prediction models | 2025, Statistics in Medicine 44 | J | [10.1002/sim.10320](https://doi.org/10.1002/sim.10320) | V-abs |
| 26 | Saito, Rehmsmeier. The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets | 2015, PLOS ONE 10, e0118432 | J | [10.1371/journal.pone.0118432](https://doi.org/10.1371/journal.pone.0118432) | V-abs |
| 27 | McDermott, Zhang, Hansen et al. A closer look at AUROC and AUPRC under class imbalance | 2024, NeurIPS | C | [2401.06091](https://arxiv.org/abs/2401.06091) | V-part |
| 28 | Niculescu-Mizil, Caruana. Predicting good probabilities with supervised learning | 2005, ICML | C | [10.1145/1102351.1102430](https://doi.org/10.1145/1102351.1102430) | V-abs |
| 29 | Dimitriadis, Gneiting, Jordan. Stable reliability diagrams for probabilistic classifiers | 2021, PNAS 118 | J | [10.1073/pnas.2016191118](https://doi.org/10.1073/pnas.2016191118) | V-abs |
| 30 | Balkema, de Haan. Residual life time at great age | 1974, Annals of Probability 2, 792–804 | J | [10.1214/aop/1176996548](https://doi.org/10.1214/aop/1176996548) | V-meta |
| 31 | Pickands. Statistical inference using extreme order statistics | 1975, Annals of Statistics 3, 119–131 | J | [10.1214/aos/1176343003](https://doi.org/10.1214/aos/1176343003) | V-meta |
| 32 | Davison, Smith. Models for exceedances over high thresholds | 1990, JRSS B 52, 393–425 | J | [10.1111/j.2517-6161.1990.tb01796.x](https://doi.org/10.1111/j.2517-6161.1990.tb01796.x) | V-abs |
| 33 | McNeil, Frey. Estimation of tail-related risk measures for heteroscedastic financial time series: an extreme value approach | 2000, J. Empirical Finance 7, 271–300 | J | [10.1016/S0927-5398(00)00012-8](https://doi.org/10.1016/S0927-5398%2800%2900012-8) | V-meta |
| 34 | Byström. Extreme value theory and extremely large electricity price changes | 2005, Int. Review of Economics & Finance 14, 41–55 | J | [10.1016/S1059-0560(03)00032-7](https://doi.org/10.1016/S1059-0560%2803%2900032-7) | V-abs |
| 35 | Paraschiv, Hadzi-Mishev, Keles. Extreme value theory for heavy tails in electricity prices | 2016, J. Energy Markets 9, 21–50 | J | [10.21314/jem.2016.141](https://doi.org/10.21314/jem.2016.141) | V-abs |
| 36 | Ferro, Segers. Inference for clusters of extreme values | 2003, JRSS B 65, 545–556 | J | [10.1111/1467-9868.00401](https://doi.org/10.1111/1467-9868.00401) | V-abs |
| 37 | Velthoen, Dombry, Cai, Engelke. Gradient boosting for extreme quantile regression | 2021, arXiv | P | [2103.00808](https://arxiv.org/abs/2103.00808) | V-abs |
| 38 | Ni, Hou, Wu, Yang. AI-driven probabilistic day-ahead electricity price forecasting with tail risk mitigation via dynamic spike calibration | 2026, IEEE Trans. Consumer Electronics 72, 6417–6427 | J | [10.1109/tce.2026.3679105](https://doi.org/10.1109/tce.2026.3679105) | V-abs |
| 39 | Janczura, Weron. An empirical comparison of alternate regime-switching models for electricity spot prices | 2010, Energy Economics 32, 1059–1073 | J | [10.1016/j.eneco.2010.05.008](https://doi.org/10.1016/j.eneco.2010.05.008) | V-abs |
| 40 | Kosater, Mosler. Can Markov regime-switching models improve power-price forecasts? Evidence from German daily power prices | 2006, Applied Energy 83, 943–958 | J | [10.1016/j.apenergy.2005.10.007](https://doi.org/10.1016/j.apenergy.2005.10.007) | V-abs |
| 41 | Hellbusch, Adam, Schmeck. Forecasting electricity prices via a smooth transition regression model | 2026, arXiv | P | [2612.37459](https://arxiv.org/abs/2612.37459) | V-abs |
| 42 | Das, Schlüter. Regime-aware conditional neural processes with multi-criteria decision support for operational electricity price forecasting | 2026, Energy Economics 157, 109233 | J | [2508.00040](https://arxiv.org/abs/2508.00040) | V-abs |
| 43 | Serafin, Nitka. Data-driven calibration sample selection and forecast combination in electricity price forecasting | 2025, arXiv | P | [2510.15011](https://arxiv.org/abs/2510.15011) | V-abs |
| 44 | Lerch, Thorarinsdottir, Ravazzolo, Gneiting. Forecaster's dilemma: extreme events and forecast evaluation | 2017, Statistical Science 32, 106–127 | J | [10.1214/16-sts588](https://doi.org/10.1214/16-sts588), [1512.09244](https://arxiv.org/abs/1512.09244) | V-part |
| 45 | Gneiting, Ranjan. Comparing density forecasts using threshold- and quantile-weighted scoring rules | 2011, J. Business & Economic Statistics 29, 411–422 | J | [10.1198/jbes.2010.08110](https://doi.org/10.1198/jbes.2010.08110) | V-abs |
| 46 | Taillardat, Fougères, Naveau, de Fondeville. Evaluating probabilistic forecasts of extremes using CRPS distributions | 2023, Int. J. Forecasting 39, 1448–1459 | J | [10.1016/j.ijforecast.2022.07.003](https://doi.org/10.1016/j.ijforecast.2022.07.003) | V-abs |
| 47 | Allen, Koh, Segers, Ziegel. Tail calibration of probabilistic forecasts | 2025, JASA 120, 2796–2808 | J | [10.1080/01621459.2025.2506194](https://doi.org/10.1080/01621459.2025.2506194) | V-abs |
| 48 | Diebold, Mariano. Comparing predictive accuracy | 1995, J. Business & Economic Statistics 13, 253–263 | J | [10.1080/07350015.1995.10524599](https://doi.org/10.1080/07350015.1995.10524599) | V-meta |
| 49 | Giacomini, White. Tests of conditional predictive ability | 2006, Econometrica 74, 1545–1578 | J | [10.1111/j.1468-0262.2006.00718.x](https://doi.org/10.1111/j.1468-0262.2006.00718.x) | V-abs |
| 50 | Künsch. The jackknife and the bootstrap for general stationary observations; Politis, Romano. The stationary bootstrap | 1989, Annals of Statistics 17, 1217–1241; 1994, JASA 89, 1303–1313 | J | [10.1214/aos/1176347265](https://doi.org/10.1214/aos/1176347265), [10.1080/01621459.1994.10476870](https://doi.org/10.1080/01621459.1994.10476870) | V-meta |
| 51 | Nowotarski, Weron. Computing electricity spot price prediction intervals using quantile regression and forecast averaging | 2015, Computational Statistics 30, 791–803 | J | [10.1007/s00180-014-0523-0](https://doi.org/10.1007/s00180-014-0523-0) | V-abs |
| 52 | Henzi, Ziegel, Gneiting. Isotonic distributional regression | 2021, JRSS B 83, 963–993 | J | [10.1111/rssb.12450](https://doi.org/10.1111/rssb.12450) | V-abs |
| 53 | Lipiecki, Uniejewski, Weron. Postprocessing of point predictions for probabilistic forecasting of day-ahead electricity prices | 2024, Energy Economics 139, 107934 | J | [10.1016/j.eneco.2024.107934](https://doi.org/10.1016/j.eneco.2024.107934) | V-part |
| 54 | Marcjasz, Narajewski, Weron, Ziel. Distributional neural networks for electricity price forecasting | 2023, Energy Economics 125, 106843 | J | [10.1016/j.eneco.2023.106843](https://doi.org/10.1016/j.eneco.2023.106843) | V-abs |
| 55 | Lettner, El Ashhab, Schäfer. Investigating calibration challenges in probabilistic electricity price forecasting | 2026, ACM Sustainability Week Companion | C | [2606.09517](https://arxiv.org/abs/2606.09517) | V-abs |
| 56 | Kath, Ziel. Conformal prediction interval estimation and applications to day-ahead and intraday power markets | 2021, Int. J. Forecasting 37, 777–799 | J | [10.1016/j.ijforecast.2020.09.006](https://doi.org/10.1016/j.ijforecast.2020.09.006) | V-abs |
| 57 | Zaffran, Dieuleveut, Féron, Goude, Josse. Adaptive conformal predictions for time series | 2022, arXiv (venue not checked) | P | [2202.07282](https://arxiv.org/abs/2202.07282) | V-abs |
| 58 | O'Connor, Bahloul, Rossi, Prestwich et al. Conformal prediction for electricity price forecasting in the day-ahead and real-time balancing market | 2025, Energy and AI 21, 100571 | J | [10.1016/j.egyai.2025.100571](https://doi.org/10.1016/j.egyai.2025.100571) | V-abs |
| 59 | Ansari, Shchur, Küken et al. Chronos-2: from univariate to universal forecasting | 2025, arXiv | P | [2510.15821](https://arxiv.org/abs/2510.15821) | V-part |
| 60 | Hollmann, Müller, Purucker et al. Accurate predictions on small data with a tabular foundation model | 2025, Nature 637, 319–326 | J | [10.1038/s41586-024-08328-6](https://doi.org/10.1038/s41586-024-08328-6) | V-abs |
| 61 | Hoo, Müller, Salinas et al. From tables to time: extending TabPFN-v2 to time series forecasting | 2026, TMLR | J | [2501.02945](https://arxiv.org/abs/2501.02945) | V-part |
| 62 | Das, Kong, Sen, Zhou. A decoder-only foundation model for time-series forecasting (TimesFM) | 2023, arXiv (venue not checked) | P | [2310.10688](https://arxiv.org/abs/2310.10688) | V-abs |
| 63 | Woo, Liu, Kumar et al. Unified training of universal time series forecasting transformers (Moirai) | 2024, ICML | C | [2402.02592](https://arxiv.org/abs/2402.02592) | V-abs |
| 64 | Hornek, Sartipi, Tchappi, Fridgen. Benchmarking pre-trained time series models for electricity price forecasting | 2025, EEM conference | C | [10.1109/eem64765.2025.11050326](https://doi.org/10.1109/eem64765.2025.11050326) | V-abs |
| 65 | Lettner, El Ashhab, Hagenmeyer et al. Assessing the performance-efficiency trade-off of foundation models in probabilistic electricity price forecasting | 2026, arXiv | P | [2604.14739](https://arxiv.org/abs/2604.14739) | V-abs |
| 66 | Bui, Mascarenhas, Verstraeten et al. Empirical evaluation of time series foundation models for day-ahead and imbalance electricity price forecasting in Belgium | 2026, arXiv | P | [2605.17045](https://arxiv.org/abs/2605.17045) | V-part |
| 67 | Berthelier, Baranova, Pantea et al. Investigating simple target-covariate relationships for Chronos-2 and TabPFN-TS | 2026, arXiv | P | [2605.12200](https://arxiv.org/abs/2605.12200) | V-abs |
| 68 | Decker, Tresp. Evaluating uncertainty calibration in probabilistic time series foundation models | 2026, NeurIPS (as stated on arXiv) | C | [2611.03592](https://arxiv.org/abs/2611.03592) | V-part |
| 69 | Fan, Wei, Mei. Market-information-aware gated-LoRA of foundation models for transferable day-ahead electricity price forecasting | 2026, arXiv | P | [2608.11359](https://arxiv.org/abs/2608.11359) | V-abs |
| 70 | Lahiri, Sheng. Measuring forecast uncertainty by disagreement: the missing link | 2010, J. Applied Econometrics 25, 514–538 | J | [10.1002/jae.1167](https://doi.org/10.1002/jae.1167) | V-abs |
| 71 | Boero, Smith, Wallis. Uncertainty and disagreement in economic prediction: the Bank of England survey of external forecasters | 2008, The Economic Journal 118, 1107–1127 | J | [10.1111/j.1468-0297.2008.02162.x](https://doi.org/10.1111/j.1468-0297.2008.02162.x) | V-abs |
| 72 | Whitaker, Loughe. The relationship between ensemble spread and ensemble mean skill | 1998, Monthly Weather Review 126, 3292–3302 | J | [journal PDF](https://journals.ametsoc.org/downloadpdf/journals/mwre/126/12/1520-0493_1998_126_3292_trbesa_2.0.co_2.pdf) | V-abs |
| 73 | Lakshminarayanan, Pritzel, Blundell. Simple and scalable predictive uncertainty estimation using deep ensembles | 2017, NIPS | C | [1612.01474](https://arxiv.org/abs/1612.01474) | V-abs |
| 74 | Abe, Buchanan, Pleiss et al. Deep ensembles work, but are they necessary? | 2022, arXiv (venue not checked) | P | [2202.06985](https://arxiv.org/abs/2202.06985) | V-abs |
| 75 | Geifman, El-Yaniv. Selective classification for deep neural networks | 2017, arXiv (venue not checked) | P | [1705.08500](https://arxiv.org/abs/1705.08500) | V-abs |
| 76 | Inácio, Cerqueira, Barandas, Soares. Selective time series forecasting via metalearning | 2026, arXiv | P | [2606.23448](https://arxiv.org/abs/2606.23448) | V-abs |
| 77 | Stradiotti, Devos, Monreale et al. Bounded-abstention multi-horizon time-series forecasting | 2026, arXiv | P | [2602.04714](https://arxiv.org/abs/2602.04714) | V-abs |
| 78 | Uniejewski. Smoothing quantile regression averaging | 2025, J. Commodity Markets 39, 100501 | J | [10.1016/j.jcomm.2025.100501](https://doi.org/10.1016/j.jcomm.2025.100501) | V-abs |
| 79 | Maciejowska, Lipiecki, Uniejewski. Statistical and economic evaluation of forecasts in electricity markets: beyond RMSE and MAE | 2026, Energy Conversion and Management 356, 121408 | J | [10.1016/j.enconman.2026.121408](https://doi.org/10.1016/j.enconman.2026.121408) | V-part |
| 80 | Lipiecki, Kourentzes, Weron. Stealing profits: spread-based temporal hierarchy forecasting for day-ahead electricity markets | 2026, arXiv | P | [2609.23223](https://arxiv.org/abs/2609.23223) | V-abs |
| 81 | Hirsch, Ziel. Probabilistic forecasting for day-ahead electricity prices, battery trading strategies and the economic evaluation of predictive accuracy | 2026, arXiv | P | [2604.19580](https://arxiv.org/abs/2604.19580) | V-part |

## 8. Not verified or left out

- **Only the record confirmed (V-meta):** [30], [31], [33], [48], [50]. They are standard references; what is said about [33] follows its title and the description of the method in [8] and [34].
- **Read indirectly:** [3], [10], [17], [19], [21], [34], [39] and [40] were read through an automated page summary, so details should be checked in the original before they are quoted in a paper.
- **Results tables not seen:** [10], [19], [35] and [38]. Their positive results come from the abstracts.
- **Existing but not used, content not read:** Krüger & Nolte (2016), Disagreement versus uncertainty, [10.1016/j.jbankfin.2015.05.007](https://doi.org/10.1016/j.jbankfin.2015.05.007); Zarnowitz & Lambros (1987), Consensus and uncertainty in economic prediction, [10.1086/261473](https://doi.org/10.1086/261473); Manner, Türk & Eichler (2016), multivariate price spikes, [10.1016/j.eneco.2016.10.006](https://doi.org/10.1016/j.eneco.2016.10.006); Nowotarski & Weron (2018), review of probabilistic forecasting, [10.1016/j.rser.2017.05.234](https://doi.org/10.1016/j.rser.2017.05.234); Marchesi, Ballarino & Brusaferri (2025), Moirai on four markets, [10.3390/en18236269](https://doi.org/10.3390/en18236269).
- **Open facts:** how SMARD computes hourly prices since October 2025; when exactly the wind and solar forecast used here is published.
