# Experiment log

One entry per experiment, failures included. The machine-readable log, one line per run with code version, data hash and seed, is [experiments.jsonl](../results/experiments.jsonl).
Results: [RESULTS.md](RESULTS.md). V = validation (July 2024 – December 2025), E = 2026.

| ID | Question | What was run | Outcome | Decision |
|---|---|---|---|---|
| E00 | RQ1, RQ2 | Events, episodes, clustering, market conditions | Strong clustering; events sit at the ends of residual demand | Rolling 99% limit is the primary event |
| E01 | RQ3 | 7 classifier settings × 2 training spans × settings A, B, W, plus class weights and a 2-year window (V) | High, B: 0.70 to 0.71 for the trees. Class weights and shorter windows no clear help | Chosen by the written rule, see `configs/selected.yaml` |
| E02 | RQ3 | Frozen detectors and direct scores on 2026 | H1 inconclusive, H1n no useful effect | A good forecast is enough as a starting point |
| E03 | RQ5 | Residual tails: normal, empirical, Pareto; constant and forecast-dependent scale | Tail choice does not matter, scale does | Empirical tail recommended |
| E04 | RQ4 | Ablation of five input groups (V, E); TabPFN-2 as a direct classifier (exploratory) | D and E do not improve the ranking over A+B+C in 2026; log loss for negative prices slightly better. TabPFN-2: 0.643 high, 0.903 negative | H2, H2n: no useful effect |
| E05 | RQ6 | Regime mixtures, correction without regimes, oracle | Extremes better, all other hours worse | H4 not supported |
| E06 | Failure | Failure classifiers against width, disagreement and others | Width / recent error limit is best | H5: no useful effect |
| E07 | RQ8 | Battery with 7 sets of assumptions; value of alarms | 97.6% of perfect foresight with every good forecast | H6 not supported |
| E08 | RQ7 | Eight planned tests with Holm correction | None supported | – |
| E09 | RQ7 | 20 definitions, 14 periods, 8 training windows, 4 block lengths | Same picture everywhere | – |
| E10 | – | Case studies by rule; importance by shuffling | See the report | – |
| E11 | Timing | Chronos-2 with strict, weather and late information | Largest effect of the study | Setting W is the basis of the 2027 test |
| E12 | – | Every score on 20 January 2025 | 1 of 37 raises an alarm | – |
| E13 | RQ3, RQ4 | Comparisons asked for by the second review (`20_review_checks.py`) | Residual tail as good as the classifier for high prices; more than half of the alarm days false | Claims in RESULTS.md corrected |

## Runs that failed or were thrown away

| What | Why | What was done |
|---|---|---|
| First validation of all classifiers | Only the 10–90% quantiles were available, and one direct score had no price scaling | Run again with 21 quantiles and scaled scores, before 2026 was scored |
| `15_weather.py chronos`, twice | LightGBM and PyTorch in one process crash on macOS (OpenMP) | The script no longer loads LightGBM |
| Weather proxy, first version | Sunshine was one hour late (review finding 3) | Corrected and run again before 2026 was scored |
| GEV fit for 2021 | Bad starting values gave ξ = 5.5 | Sensible start; 0.75 now |
| Kolmogorov–Smirnov p-values of the GEV | Too optimistic, because the parameters come from the same data | Column dropped |
| TabPFN-2 classifier on the CPU | Too slow and too much memory | Apple GPU, 2,000 rows per month |
| `09_evaluate.py timing`, first run | Strict LEAR was not finished | Run again |
| Claims "the classifier gives a probability", "uncertainty adds nothing", "strict information costs more than any model choice" | Second review: too strong or tested against a weak opponent | Corrected everywhere, findings 20 to 24 |
| Statement "no method would have flagged 20 January 2025" | Written after checking four scores; a check of all 37 found one | Corrected, now a script (E12) |

## How many things were tried

On validation: 7 classifier settings on up to 2 training spans per event and information setting, their versions without groups D and E, 2 class-weight and 2 window variants, 7 to 17 direct scores, 6 tails per event, 5 regime
variants, 10 failure scores. That is why choices were made on validation only, by rule, and why only the eight planned comparisons are tested.
