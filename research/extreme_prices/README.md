# Can we anticipate extreme electricity prices?

An extension of the main study. Pretrained models forecast German day-ahead prices well, but miss the largest spikes. Here the question is smaller: **can we say, the day before, that an extreme hour is likely?**

**Short answer:** often, yes, but with many false alarms. A good price forecast compared with a sensible limit does most of the work. Special detectors, tail theory and regime models gave no clear gain. Knowing tomorrow's wind and sun *before* the auction did.

![What the late wind and solar forecast is worth](results/figures/20_information_timing.png)

| 2026 | Result |
|---|---|
| High-price days with an alarm in at least one extreme hour | 52 of 52 with the late forecast, 50 of 52 with weather data available before the auction |
| False alarms, high prices | 24 and 19 hours per 30 days; the plan was 10. More than half of the alarm days had no high hour |
| Planned improvements that were supported | 0 of 8 |
| Largest effect | Weather data in time: average precision for high prices from 0.40 to 0.62 |

2026 was not used to choose models, but it is not an untouched test year. Main results use a wind and solar forecast that is published after the auction; this is always stated.

## Where to start

- [Report](reports/REPORT.md) ([PDF](reports/REPORT.pdf)): the study from question to conclusion
- Notebooks: [1 events](notebooks/01_events_and_conditions.ipynb), [2 tail theory](notebooks/02_extreme_value_theory.ipynb), [3 detection](notebooks/03_detecting_extremes.ipynb), [4 regimes, failures, value](notebooks/04_regimes_failures_value.ipynb)
- [Results](documentation/RESULTS.md), [limitations](documentation/LIMITATIONS.md), [next steps](documentation/NEXT_STEPS.md)
- [Plan](documentation/RESEARCH_PLAN.md), [decisions](documentation/DECISIONS.md), [reviews](documentation/REVIEW_LOG.md), [protocol for 2027](documentation/PROSPECTIVE_PROTOCOL.md)
- [Literature](documentation/LITERATURE_REVIEW.md), [data audit](documentation/DATA_AUDIT.md), [what is known when](documentation/INFORMATION_AVAILABILITY.md)

## Layout

```
src/extreme/     events, features, models, tails, regimes, battery, statistics
scripts/         01 to 20, one per step
configs/         protocol.yaml (fixed rules), selected.yaml (choices from the validation period)
results/         tables, metrics, figures, predictions, experiments.jsonl
tests/           leakage, metrics, battery, tails, real data
```

## Run it

```bash
uv pip install --python .venv/bin/python -e ".[extremes]"
bash research/extreme_prices/run_all.sh            # everything; several hours the first time, CPU only
bash research/extreme_prices/run_all.sh results    # evaluation and figures from saved forecasts
```

It needs the data of the main study (`data/test_2026/DE_RECENT.csv`) and its saved forecasts. The TabPFN-2 classifier (script 12) needs its own environment and is not part of `run_all.sh`.

Data: Bundesnetzagentur | SMARD.de (CC BY 4.0). Weather: Open-Meteo (CC BY 4.0).
