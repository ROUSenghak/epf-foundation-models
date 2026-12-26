# Story figures in the style of the Chronos-2 paper

Written by `scripts/21_paper_style_story.py`. Do not edit by hand: the numbers are computed from the data.

![Figure 1](1_error_density.png)

**Figure 1: Chronos-2 is close to the real price more often.** Kernel density of the hourly errors in 2025. Zero-shot Chronos-2 is within €10/MWh of the real price in 65% of hours, against 59% for LEAR and 37% for the naive forecast. Errors beyond ±€80 are not shown. Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market.

![Figure 2](2_price_ridgeline.png)

**Figure 2: The market these models must predict keeps changing.** Kernel density of hourly prices for each year. Every year is scaled to the same height, so compare position and width. Orange marks 2022, the energy crisis. Hours with a negative price rose from 210 in 2019 to 573 in 2025. Prices outside −€100 to €500 are not shown. Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market.

![Figure 3](3_renewables_density.png)

**Figure 3: More wind and sun, lower prices.** Density of all hours of 2025; darker means more hours. The orange line is the median price in steps of 5 GW: it falls from €117 with almost no wind and sun to −€2 at the windiest and sunniest hours. 1.1% of hours fall outside the price range shown. Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market.

![Figure 4](4_daily_duel.png)

**Figure 4: Chronos-2 beats LEAR on 66% of days.** Each point is one day of 2025. Below the dashed line, zero-shot Chronos-2 has the lower mean absolute error. Both axes are logarithmic. The largest error of Chronos-2 is on 20 January, the day of the price spike in Figure 6. Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market.

![Figure 5](5_inputs_vs_training.png)

**Figure 5: Better inputs helped, fine-tuning did not.** Mean absolute error of Chronos-2 in 2025; lower is better. Adding the demand, wind and solar forecasts cuts the error from 17.6 to 10.8 €/MWh, below LEAR (dashed line). The three fine-tuned versions use the same inputs and reach 11.3, 10.8 and 10.9. Error bars are 95% intervals from resampling whole weeks. Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market.

![Figure 6](6_spike_day.png)

**Figure 6: The day every model got wrong.** Real price and forecasts on 20 January 2025, the day with the highest price of the year. The price reached €583/MWh; Chronos-2 expected €193 and LEAR €216 for that hour. Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market.

![Figure 7](7_typical_week.png)

**Figure 7: Each model against the real price in a typical week.** 19 May to 25 May 2025. The week was chosen by rule: its error, averaged over all six models, is the closest to the median week. Shading marks the error. In this single week TabPFN-2 is best (9.4 €/MWh); over all of 2025 it is the average of both AIs. “Both AIs” is the average of Chronos-2 and TabPFN-2. Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market.

![Figure 8](8_price_landscape.png)

**Figure 8: The electricity price landscape.** Typical (locally weighted median) price in 2025 by hour of the day and wind + solar forecast, as a surface (a) and as a map (b). The highest typical price is €179/MWh, around 18:00 with 1 GW of wind and sun. At midday with 53 GW it is about €0. Combinations with fewer than 30 nearby hours are left out (grey in b). Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market.

![Figure 9](9_price_carpet.png)

**Figure 9: The sun is carving a hole in the middle of the day.** Hourly price minus the average price of the same day, smoothed over 15 days. Blue hours are cheaper than the daily average, orange hours more expensive. From April to September, 12:00–15:00 was 16% cheaper than the average hour in 2019 and 84% cheaper in 2025. Differences beyond ±€80 take the darkest colour. Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market.

![Figure 10](10_error_clock.png)

**Figure 10: The evening is the hardest time to predict.** Mean absolute error by hour of the day on a 24-hour clock, 2024 and 2025 together; closer to the centre is better. For the average of both AIs, the hardest hour is 19:00–20:00 (€16/MWh) and the easiest is 01:00–02:00 (€6/MWh). Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market.

![Figure 11](11_lead_over_lear.png)

**Figure 11: The two AIs together beat LEAR in 24 of 24 months.** Daily mean absolute error of LEAR minus that of each model, added up from January 2024 to December 2025. A rising line means the model is beating LEAR. Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market.

![Figure 12](12_opposite_errors.png)

**Figure 12: In 24% of hours, the two AIs miss in opposite directions.** Joint density of the errors of Chronos-2 and TabPFN-2; darker means more hours. In the green corners one model is too high and the other too low, so averaging cancels part of the errors. 7% of hours fall outside the range shown. Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market.

![Figure 13](13_best_mix.png)

**Figure 13: Two AIs are better than one.** Mean absolute error for every weighting of Chronos-2 and TabPFN-2. Stars mark the best weight in hindsight: 44% Chronos-2 in 2024 and 29% in 2025. The simple 50/50 average is within 1.4% of the best mix in both years. The vertical axis does not start at zero. Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market.

![Figure 14](14_uncertainty_fan.png)

**Figure 14: The AIs also say how sure they are.** Predicted intervals of the average of both AIs for 1 to 7 December 2025, the week with the median error. Over all of 2025, 82% of real prices fell inside the 80% interval. Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market.

![Figure 15](15_copy_error.png)

**Figure 15: Yesterday is the best clue, then prices one week ago stand out.** Mean absolute error of copying the price from k days ago, 2019 to 2023; lower is better. Copying yesterday gives 26 €/MWh and copying the same day last week 35, better than three to six days ago. Error bars are 95% intervals from resampling whole weeks. Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market.

![Figure 16](16_taming_spikes.png)

**Figure 16: Spikes are pulled closer, not deleted.** Hourly prices from 2019 to 2023 after linear scaling (a) and after the asinh scaling used for the trained models (b). The highest price, €871/MWh, moves from 17 typical steps above the median to 3.5. The order of the prices does not change. Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market.

![Figure 17](17_input_map.png)

**Figure 17: What a model sees before predicting one day: 240 numbers.** The inputs of LEAR and the DNN for one example day: ten blocks of 24 hourly values. Prices are known only for past days; the demand, wind and solar forecasts are also known for the day itself (full colour). Each kind of data has its own scale. Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market.

![Figure 18](18_lear_inputs.png)

**Figure 18: LEAR leans most on yesterday's prices.** Share of LEAR's total weight for each block of 24 inputs (absolute coefficient times the spread of the input, averaged over the 24 hourly models), trained on 2020 to 2023. Yesterday's prices carry 21%. LEAR keeps about 103 of the 240 inputs for each hour and drops the rest. Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market.

![Figure 19](19_fair_split.png)

**Figure 19: How we avoid fooling ourselves.** (a) Each year has one job; 2026 stays sealed and is scored once. (b) A model never sees prices from the days it must predict. The example uses a window of four years of history that moves forward with each prediction (orange). Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market.

![Figure 20](20_ranking.png)

**Figure 20: The two AIs together miss 19% (2024) and 22% (2025) less than LEAR.** Mean absolute error of every model; lower is better. “Both AIs” is the average of Chronos-2 and TabPFN-2. Error bars are 95% intervals from resampling whole weeks. n.s.: no significant difference between the two best models (one-sided Diebold–Mariano test at 5% and 95% interval of the gain above zero). Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market.

![Figure 21](21_finetune_curves.png)

**Figure 21: With too little data, fine-tuning makes the model worse again.** Validation loss on 2024 while fine-tuning Chronos-2 on 3, 12 or 48 months of prices; lower is better. Stars mark the best step: 500, 1000 and 1600. The vertical axis does not start at zero. Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market.

![Figure 22](22_ideas.png)

**Figure 22: We tried ten ideas and one clearly helped.** Change in mean absolute error compared with zero-shot Chronos-2; left is better. Lines are 95% intervals from resampling whole weeks. Purple: the interval is below zero in every year tested. Orange: above zero in every year tested (fine-tune on 3 months, history of 28 days, not 85, add gas, coal, CO₂ prices). Grey: no clear change. Fine-tuning was tested on 2025 only. Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market.

![Figure 23](23_information_first.png)

**Figure 23: Weather and demand forecasts cut the error by 38%.** Mean absolute error in 2025 by type of hour; lower is better. The gain is largest in very windy or sunny hours (45%), defined in advance as a wind + solar forecast above the top-20% limit of 2024. Error bars are 95% intervals from resampling whole weeks. Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market.

![Figure 24](24_error_shapes.png)

**Figure 24: The two AIs together land within €10 of the real price 70% of the time.** Kernel density of forecast minus real price for every hour of 2024 and 2025, all on the same scale; taller and narrower is better. The columns give the share of hours within €10/MWh and the mean error (negative means too low on average). Errors beyond ±€60 are not shown. Data: Bundesnetzagentur | SMARD.de (CC BY 4.0), German day-ahead market.
