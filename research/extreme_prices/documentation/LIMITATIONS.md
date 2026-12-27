# Limitations

## Of the evidence

1. **2026 is not an untouched test year.** Its forecast errors were published before this study began, and the rolling definition of a high
   price was chosen partly because of 2026 prices. Models, settings, baselines and cut-offs were chosen without 2026. For settings A and W and for 200 €/MWh, the choices were frozen after
   the 2026 results of setting B were known; the written rule left no freedom.
2. **Few independent events.** 162 high hours in 2026 fall on 52 days. A difference in average precision between two detectors is only visible
   from about 0.12 on. "Inconclusive" is therefore a common and honest answer here, not a sign that two methods are equal.
3. **One market.** Germany-Luxembourg, day-ahead. Nothing here says how the methods do in the intraday or balancing markets or elsewhere.
4. **The interval method is slightly optimistic.** With two equally good scores it excluded zero in 6–11% of simulations instead of 5%.
   Adjusted p-values between 0.02 and 0.05 are weak evidence.
5. **Many secondary numbers.** Only the hypotheses listed in the plan are corrected for multiple testing. Tables of ablations, regimes, seasons
   and definitions describe; they do not prove.

## Of the information

6. **The main results use a forecast that comes too late.** The wind + solar forecast for day D is published after the auction. Everything in
   setting B is a retrospective benchmark. Settings A and W are the ones that could have been run in time.
7. **Vintages cannot be checked.** SMARD shows the latest value it holds. A few demand forecasts may have been revised after the auction, so
   even setting A is not proven to be exact.
8. **Setting W is a cautious stand-in.** Its weather runs are at least 48 hours old; a trader at noon has newer ones. In setting W the classifier is also
   trained on the published wind + solar forecast before May 2024 and on the stand-in afterwards, so it may trust that input too much. The constants of the stand-in (ridge 30, 450 days, half-life 180 days, turbine curve) were set once by hand and
   never varied, so they are not tuned, and other values might do better. The script does print its gap to the published forecast in 2026.
9. **Missing drivers.** No outages, no fuel or carbon prices, no neighbouring markets, no reserve margin. Some spikes come from these.
10. **Chronos-2 may have seen part of the price history** during pretraining, most likely for the years before 2025.

## Of the data

11. **The largest price of the period is not in the data.** On 26 June 2024 EPEX cleared at up to 2,325.83 €/MWh after a technical failure; SMARD
    shows the prices of the other exchanges (maximum 134.39).
12. **Hourly prices are averages of four quarter-hours since 1 October 2025,** which flattens peaks.
13. **Prices have a floor** (−500, since 29 May 2026 −600). A tail model for negative prices says nothing beyond it.

## Of the methods

14. **A rolling limit means "unusual for this season", not "expensive".** After a long expensive period, a high price stops counting as high.
15. **TabPFN-2 has saved quantiles from 10% to 90% only,** and only from 2024 on. Its own view of rare events could not be tested as fully as that
    of Chronos-2. As a direct classifier it saw 2,000 hours per month because of the 8 GB of memory.
16. **The tail models assume one shape for all hours** after dividing by the forecast range. Real tails may differ by hour and season.
17. **Importance and ablation do not show causes.** Prices, demand, wind and solar move together. "Market conditions around extremes" is a
    description of association.
18. **The battery is a simulation.** One small battery that does not move the price, no fees, no intraday trading, a simple wear cost. The
    amounts are hypothetical, never earned.
