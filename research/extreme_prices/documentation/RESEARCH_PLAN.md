# Research plan

*Fixed on 27 December 2026, before any detection score was computed on 2026. Settings: [protocol.yaml](../configs/protocol.yaml).*

**Question.** The existing study forecasts the price level well but misses the largest spikes (20 January 2025, 17:00: price
583.40, forecast 221). Can we at least say, the day before, that an extreme hour is likely?

## What was already known when this plan was written

This is a retrospective study. The 2026 forecast errors had been published in the original study, and for this plan the
2026 prices were used to count events per definition and to describe the monthly price level. No detector, probability or
classifier had been scored on 2026. So 2026 is a year not used for *choices* here, but not an untouched test set. A clean
test is specified for 2027 in [PROSPECTIVE_PROTOCOL.md](PROSPECTIVE_PROTOCOL.md).

## Events

| Name | Definition | Role |
|---|---|---|
| high | price > 99% quantile of the hourly prices of the 90 previous delivery days | primary |
| neg | price < 0 | co-primary |
| high200 | price > 200 €/MWh | secondary |

Other windows, quantiles, fixed levels and price jumps are sensitivity analyses. An episode is a run of consecutive extreme
hours and may cross midnight; allowing gaps of up to 3 hours is a sensitivity analysis.

## Information settings

- **B, retrospective:** same inputs as the original study, including the wind + solar forecast for day D (published after the auction).
- **A, strict:** only what is published before noon on D-1. Chronos-2 and LEAR are run again without that forecast.
- **W, strict + weather:** A plus archived weather forecasts issued before the auction, if a usable archive exists.

Results in B are never described as achievable in practice.

## Hypotheses and decision rules

A hypothesis is supported only if the 2026 difference has the right sign, its 95% day-block bootstrap interval excludes zero, and
its Holm-adjusted p-value over this family is below 0.05. Setting B for all, because TabPFN-2 exists only there; H1 and H1n are repeated in A.

| | Hypothesis | Measure |
|---|---|---|
| H1 / H1n | The best dedicated classifier ranks high / negative hours better than the best score taken directly from a price forecast | average precision (AP) |
| H2 / H2n | Adding uncertainty (D) and disagreement (E) to a classifier that already has prices, fundamentals and point forecasts (A+B+C) helps | AP |
| H3 | A generalised Pareto tail on forecast residuals gives better event probabilities than the empirical residual distribution | log loss |
| H4 | A probability-weighted regime model has a lower error than the 50/50 mix | MAE of all hours; the MAE on extreme hours is reported next to it |
| H5 | A failure classifier ranks large errors of the mix better than the width of its 80% range | AP |
| H6 | A battery earns more with the regime-aware forecast than with the mix | daily profit |

"Best" always means best on the validation period (July 2024 to December 2025), never on 2026. That holds for the baseline too.

## Order of work

0 audit, literature, protocol · 1 description of events · 2 baselines · 3 classifiers · 4 EVT · 5 uncertainty and disagreement ·
6 regimes and failures · 7 robustness, inference, independent review · 8 battery and alert value · 9 report

## What would count against the project's hopes

- The score `forecast - threshold` is as good as every classifier: then no dedicated detector is needed.
- D and E add nothing: then foundation-model uncertainty is not an early-warning signal beyond the forecast itself.
- Results in A collapse: then the detection skill in B comes mostly from information that arrives too late.
