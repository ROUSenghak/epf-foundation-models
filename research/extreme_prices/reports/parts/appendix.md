## Appendix A: Reproducibility

- Code, settings and saved predictions are in `research/extreme_prices`. `run_all.sh` repeats every step in order; the random seed is 42 throughout.
- Every run is logged with code version, data hash, seed and period in `results/experiments.jsonl`.
- Choices were committed before the matching 2026 scores: `cbe52a9` for the retrospective setting, `d2bc4e1` for the strict and weather settings. The dates are local git dates, so they are a record, not a proof.
- Chronos-2 runs on a CPU with a fixed revision and reproduces the forecasts of the earlier study to within 3e-5 €/MWh. TabPFN-2 as a classifier ran on an Apple GPU with 2,000 past hours per month.

## Appendix B: Settings chosen on validation

| Event | Setting | Classifier | Direct score |
|---|---|---|---|
| High | B | boosted trees, trained from 2024 | TabPFN-2, scaled |
| High | A, W | logistic regression (L2, C = 1), from 2020 | mix (A), Chronos-2 (W), scaled |
| Negative | A, B, W | logistic regression (L2, C = 0.01), from 2020 | A: mix, forecast − limit. B: mix, range. W: Chronos-2, probability |
| Above 200 €/MWh | B | boosted trees, from 2020 | mix, range |

Rule: among settings within 0.01 of the best average precision, take the simplest. Boosted trees: 200 trees with 7 leaves (above 200 €/MWh: 300 with 15), learning rate 0.03.

## Appendix C: Review

A separate AI agent reviewed the study twice: before 2026 was scored, and after. It is not a human referee. Findings and corrections are in `documentation/REVIEW_LOG.md`.
