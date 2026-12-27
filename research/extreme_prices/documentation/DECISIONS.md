# Decisions

Each entry: what was decided, why, and what was given up. Newest last.

| # | Decision | Reason | Alternative and cost |
|---|---|---|---|
| 1 | Separate folder `research/extreme_prices/`, own package `extreme`, local branch `research/extreme-prices` | The original study stays untouched; only its public functions and saved forecasts are read | – |
| 2 | Primary event: price above the 99% quantile of the 90 previous delivery days; negative price as co-primary | Prices in 2026 are about 50% higher than in 2025. A fixed limit of 200 €/MWh would mark 15% of all 2026 hours, against 2% in 2025 | A rolling limit means "unusual for this season", not "expensive": after a crisis it stays high for up to 90 days |
| 3 | Validation July 2024 – December 2025, evaluation 2026, monthly re-fit on all earlier days | TabPFN-2 forecasts start in January 2024; six months are needed before the first fit | Only 177 high hours to choose models with, so small AP differences between classifiers mean little |
| 4 | Chronos-2 re-run on CPU for 2019–2023 with the frozen revision | 0.3 s per day; reproduces the saved 2025 forecasts to 3e-5 €/MWh. Gives four more years of genuine out-of-sample inputs, including the 2021–22 crisis | Chronos-2 may have seen part of these years in pretraining (unknown), as already noted for 2024 in the original study |
| 5 | LEAR re-run for 2020–2023 | Same reason. Its two long windows are shorter than 1,092 / 1,456 days before late 2022, because the data start in October 2018 | LEAR errors in 2020–2021 are larger than those of a fully trained LEAR |
| 6 | TabPFN-2 not extended before 2024 | Needs a GPU for hours; the "short" and "long" training spans answer the question without it | Disagreement between the two foundation models can only be learned from 2024 on |
| 7 | Strict versions of Chronos-2 and LEAR (setting A) | The wind + solar forecast is published after the auction. Chronos-2 gets it only as history; LEAR gets it shifted by one day | No strict TabPFN-2 or DNN, so A and B do not contain the same base models |
| 8 | XGBoost and scikit-learn histogram boosting left out | Same model family as LightGBM; three near-copies only add chances to pick a lucky one | – |
| 9 | No SMOTE or random oversampling; class weights only as an ablation | Synthetic hours between two real ones ignore time order and distort probabilities | – |
| 10 | Prices rescaled by day: 0 = median, 1 = threshold of the past 90 days | A model trained in cheap years must also work in expensive ones | The absolute level enters through one feature only |
| 11 | False-alarm budget of 10 hours per 30 days | About as many false alarms as real high hours (1.3% of hours), so precision near 50% is acceptable to a user | Arbitrary; full precision-recall curves are shown too |
| 12 | Empirical residual tail uses (k + 0.5) / (n + 1) | Otherwise the log loss is infinite when an event lies beyond every past residual, and any smooth tail would win by default | – |
| 13 | `data/fuel_daily.csv` not used | Its source is not documented in the repository and it stops in 2025 | Gas prices may explain level shifts; the original study found they did not help |
| 14 | Random forest reduced from 300 to 200 trees after the first validation run | Running time on a shared 8 GB machine | Validation scores were recomputed with the final setting |
| 15 | All 21 quantiles of Chronos-2 (1% to 99%) computed again and added to group D and to the direct scores | The literature review pointed out that only 10–90% had been saved, which would make the test of "uncertainty helps" (H2) unfair. Decided before any detection score on 2026; the validation was run again | TabPFN-2 still has 10–90% only: its full distribution needs a GPU |
| 16 | Brier score, log loss and ROC-AUC reported next to AP for H1 and H2 | AP alone can favour a model that ranks well and states wrong probabilities (McDermott et al.; Lin et al. 2026) | AP stays the planned measure |
| 17 | Setting W uses Open-Meteo runs started at least 48 hours before each hour | The only archive found that is certainly public before noon on D-1 and covers 2024–2026 | Older than what a trader has at noon, so W is a cautious estimate |
| 18 | A probability baseline: the best direct score turned into a probability by isotonic regression on past days | Without it, a classifier could win on Brier score only because it is calibrated and the plain score is not | – |
| 19 | Smallest difference of interest in AP: 0.05 | Set before the 2026 scores, so that "no clear effect" can be told apart from "no useful effect" | A judgement, not a derived number |
| 20 | The error on extreme hours (H4) is description only | Choosing models by their error where the outcome was extreme rewards exaggerated forecasts (Lerch et al. 2017) | – |
| 21 | EVT also tested at 300 €/MWh; battery also with 1 and 4 MWh | A Pareto tail can only help beyond the past residuals; one battery size proves little | – |
| 22 | "Best" is decided by a written rule in `scripts/17_select.py`; class weights and the 2-year window cannot be chosen | Review finding 8: without a full rule, some choices stay open until after the result is seen | The 2-year window was better for high200 on validation (0.759 against 0.742) and is not used |
| 23 | The cost of the late wind + solar forecast is measured with one base model (Chronos-2) and one classifier recipe in settings A, W and B | Review finding 2: settings A and B contain different base models, so their difference mixes two causes | Three extra sets of classifiers |
| 24 | TabPFN-2 as a direct classifier is an exploratory test, run on the Apple GPU with 2,000 training rows per month (all recent events, then random hours) | Full training sets do not fit in 8 GB. The sample is corrected in the probabilities | A weaker version of the model than a large GPU would allow. It is not part of any hypothesis |
| 25 | Alert cut-offs are carried over from validation to 2026 without adjustment | That is what a user would have had on 1 January 2026 | The budget of 10 false hours per 30 days is not kept exactly in 2026. This is reported as a result |
