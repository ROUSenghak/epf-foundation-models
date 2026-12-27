#!/bin/bash
# Reproduces every table and figure, in order. Finished parts are kept, so it can be stopped and started again.
# Needs data/test_2026/DE_RECENT.csv and the saved forecasts in results/DE_RECENT. CPU only; several hours the first time (LEAR and Chronos-2 history).
#   bash research/extreme_prices/run_all.sh            # everything
#   bash research/extreme_prices/run_all.sh results    # only the 2026 evaluation, robustness and figures
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=src:research/extreme_prices/src PYTHONWARNINGS=ignore
PY=.venv/bin/python; S=research/extreme_prices/scripts
if [ "${1:-all}" = all ]; then
  $PY $S/01_base_forecasts.py                  # Chronos-2 and LEAR: history and strict versions
  $PY $S/16_chronos_tails.py B A               # all 21 quantiles of Chronos-2
  $PY $S/15_weather.py download; $PY $S/15_weather.py proxy; $PY $S/15_weather.py chronos
  $PY $S/02_events.py
  for e in high neg high200; do for s in short long; do $PY $S/03_validate.py $e B $s; done; done
  for e in high neg; do $PY $S/03_validate.py $e A long; $PY $S/03_validate.py $e W long; done
  $PY $S/04_evt.py describe; $PY $S/04_evt.py validation
  $PY $S/17_select.py                          # the regime and failure scripts need the detectors chosen here
  $PY $S/06_regimes.py validation; $PY $S/07_failures.py validation; $PY $S/08_battery.py validation
  $PY $S/17_select.py                          # adds the choice of the failure classifier
fi
$PY $S/04_evt.py evaluation; $PY $S/06_regimes.py evaluation; $PY $S/07_failures.py evaluation; $PY $S/08_battery.py evaluation
for s in B A W; do for e in high neg; do $PY $S/09_evaluate.py detect $e $s; done; done
$PY $S/09_evaluate.py detect high200 B
$PY $S/09_evaluate.py timing; $PY $S/09_evaluate.py tests
for p in validation evaluation; do $PY $S/05_ablation.py high lgbm $p; $PY $S/05_ablation.py neg logit_l2 $p '{"C": 0.01}'; done
for w in 30 90 180 365; do $PY $S/11_robustness.py definitions $w; done
for p in fixed periods windows; do $PY $S/11_robustness.py $p; done
$PY $S/13_cases.py; $PY $S/18_spike_check.py; $PY $S/20_review_checks.py; $PY $S/10_figures_market.py; $PY $S/14_figures_results.py
$PY $S/19_carousel.py; $PY research/extreme_prices/notebooks/build.py; $PY research/extreme_prices/reports/build.py      # the report needs pandoc and xelatex
$PY -m pytest -q research/extreme_prices/tests
