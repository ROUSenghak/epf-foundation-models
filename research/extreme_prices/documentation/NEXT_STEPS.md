# Next steps

In order of expected value.

## Before 1 January 2027

1. **Decide whether to run the 2027 test** ([PROSPECTIVE_PROTOCOL.md](PROSPECTIVE_PROTOCOL.md)). It needs a computer that runs every morning. If yes, the protocol and
   `configs/selected.yaml` need a date that nobody can doubt: push the branch or use a time-stamping service. Both are your decision; nothing has been sent anywhere.

## Research

2. **Newer weather runs.** Setting W uses runs that are at least 48 hours old. The 00 UTC run of the morning would still be in time and should be better.
3. **Test the correction without regimes** (13.29 against 13.74 €/MWh in 2026) as a planned hypothesis on new data.
4. **Outages with time stamps** (REMIT, ENTSO-E). They are the most plausible missing reason for surprises such as 20 January 2025.
5. **Strict TabPFN-2** with all its quantiles. Needs a GPU for some hours.
6. **Moving alarm cut-offs,** to hold the number of false alarms steady.
7. **A second market** to see whether the findings are German.

## In the main study

8. **Done on 27 December 2026.** The README said real-world errors would be "a little higher" without the late wind and solar forecast. For Chronos-2 the increase is 61% (24.2 against 15.0 €/MWh in 2026), or 21% with archived weather.
   The README, METHODOLOGY.md and the full-story notebook now give these numbers. The older posters and the LinkedIn files still have the old sentence.
9. **The docstring in `src/epf/data.py`** calls both forecasts "available before the auction". For wind and solar that is wrong.
