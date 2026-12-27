# Can we anticipate extreme electricity prices? Technical summary

**Setting.** German day-ahead auction, hourly, October 2018 to December 2026. An hour is *high* if its price exceeds the 99% quantile of the previous 90 days, and *negative* if it is below zero. Models were chosen on July 2024 to December 2025
and evaluated on 2026 (360 days; 162 high hours on 52 days, 462 negative hours on 88 days). The score is average precision (AP); guessing gives 0.019 and 0.053.

**Compared.** Logistic regression, random forest and boosted trees against scores read directly from the forecasts of LEAR, a neural network, Chronos-2, TabPFN-2 and the average of the last two. Also Pareto tails on forecast errors, regime mixtures, failure
prediction and a battery simulation.

**Results on 2026**

| Question | Result |
|---|---|
| Classifier against direct score, high prices | 0.664 against 0.601, difference 95% interval −0.089 to 0.212: inconclusive |
| The same, negative prices | 0.885 against 0.889: no useful gain |
| Adding model uncertainty and disagreement | No better ranking; 0.713 → 0.664 for high prices |
| Pareto tail against counting past errors | Same log loss (0.0335 and 0.0334) |
| Regime model | Error in high hours −30%, total error not better (14.1 against 13.7 €/MWh) |
| Predicting large forecast errors | The width of the forecast range does it as well as a trained model |
| Battery, 1 MW / 2 MWh (simulation) | 97.6% of perfect foresight with or without regimes |
| **Inputs: strict → + archived weather → late official forecast** | **AP for high prices 0.40 → 0.62 → 0.64; error of Chronos-2 24.2 → 18.2 → 15.0 €/MWh** |

None of the eight planned hypotheses was supported after Holm correction. The effect of the inputs was a secondary comparison; its interval (+0.14 to +0.27) is far from zero.

**What to take from it.** Read alarms from a good probabilistic forecast. Spend effort on inputs that exist before the auction. Report when each input is published.

**Limits.** One market. Only 52 high-price days, so AP differences below about 0.12 stay invisible. 2026 was not used to choose models, but its forecast errors were already known. The main comparisons use the wind and solar forecast published after the auction. Alarm
cut-offs drifted: 24 false hours per 30 days instead of 10 (19 with weather data, where 50 of 52 high-price days were caught and 59 other alarm days were false).

Full report: `reports/REPORT.pdf`. A prospective test for 2027 is specified in `documentation/PROSPECTIVE_PROTOCOL.md`.
