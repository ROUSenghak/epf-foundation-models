# Progress

*Last update: 27 December 2026.*

| Phase | State |
|---|---|
| 0 Audit, literature, protocol | Done |
| 1 Description of events | Done |
| 2 Baselines | Done (settings A, W, B) |
| 3 Classifiers | Done |
| 4 Extreme value theory | Done |
| 5 Uncertainty, disagreement, ablations | Done |
| 6 Regimes and failures | Done |
| 7 Robustness, inference, reviews | Done; two reviews by a separate AI agent |
| 8 Battery and value of alarms | Done |
| 9 Report, notebooks, public material | Done, local only |

## Order of events, as recorded in git

| Commit | Content |
|---|---|
| `0565c1c` | Protocol, event definitions, leakage tests, before any score |
| `ea65f00` | Data audit, literature review, amendments |
| `53994b3` | Corrections after the first review |
| `cbe52a9` | Choices for setting B frozen; 2026 scored afterwards |
| `d2bc4e1` | Choices for A, W and 200 €/MWh frozen; those detectors scored on 2026 afterwards |
| the commit after `d2bc4e1` | Timing, tests, battery, robustness, second review with corrections, report, notebooks, public material |

All commits are local. Nothing was pushed or published.

## Reviews

32 findings in two reviews by a separate AI agent. 31 are closed. Open: number 14, a date proof for the 2027 test, which needs a decision by the owner of the repository. The reviewer did not check the figures, notebooks, report or literature review.

## How to continue

1. Read [RESULTS.md](RESULTS.md), then [NEXT_STEPS.md](NEXT_STEPS.md).
2. Tests: `PYTHONPATH=src:research/extreme_prices/src .venv/bin/python -m pytest -q research/extreme_prices/tests`
3. Repeat the evaluation, robustness checks and figures: `bash research/extreme_prices/run_all.sh results`. Finished fits are cached.
