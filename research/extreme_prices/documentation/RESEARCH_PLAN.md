# Research plan

*Fixed on 27 December 2026, before any detection score was computed on 2026. Settings: [protocol.yaml](../configs/protocol.yaml).*

**Question.** The existing study forecasts the price level well but misses the largest spikes (20 January 2025, 17:00: price
583.40, forecast 221). Can we at least say, the day before, that an extreme hour is likely?

## What was already known when this plan was written

This is a retrospective study. The 2026 forecast errors had been published in the original study. For this plan the 2026 prices
were used to count events per definition and to describe the price level and the market conditions around events, and **the rolling
definition of a high price was chosen partly because of 2026 prices** (decision 2). No detector, probability or classifier had been
scored on 2026: models, settings, baselines and cut-offs are chosen without it. So 2026 is held out for *models*, not for the
event definition, and it is not an untouched test set. The fixed limit of 200 €/MWh is therefore reported with the same detail. A clean test is
specified for 2027 in [PROSPECTIVE_PROTOCOL.md](PROSPECTIVE_PROTOCOL.md).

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
- D and E add nothing: then foundation-model uncertainty and disagreement give no warning beyond the point forecasts of all models.
- With the same single model, scores fall sharply from B to A: then much of the detection skill comes from information that arrives too late.

## Changes after the independent review (before any 2026 detection score)

The review of 27 December 2026 found no leakage and five major points ([REVIEW_LOG.md](REVIEW_LOG.md)). Changes:

- The direct scores get the same price scaling as the classifiers, and the baseline is chosen again on validation.
- H2: both arms get their own settings from the same grid.
- Information settings are compared with one base model (Chronos-2) and one recipe in A, W and B.
- Sunshine in setting W is moved by one hour.
- **Power.** The standard error of the AP difference in H1 is 0.04–0.05 on validation, so 2026 can reliably show only a difference of about 0.12.
  H1 is called *inconclusive* when its interval contains both 0 and 0.05, and *no useful effect* only when the upper end is below 0.05. For H3 the
  smallest useful gain is 1% of the log loss.
- The bootstrap excluded zero in 6–11% of simulations with equal scores, not 5%: adjusted p-values between 0.02 and 0.05 are weak evidence.
