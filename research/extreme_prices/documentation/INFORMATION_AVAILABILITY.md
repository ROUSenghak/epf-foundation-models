# Information availability before the DE-LU day-ahead auction

Checked on 27 December 2026. D is the delivery day. The auction closes at 12:00 CET/CEST on D-1.

How claims are marked:

- **[opened]**: the source text was opened and read.
- **[tested]**: a small API call was made on 27 December 2026.
- **[inferred]**: our reasoning from opened or tested facts.
- **[search only]**: seen only in a search-engine summary; the page itself was not opened.
- **[not verified]**: no source found, or the source could not be opened.

This file quotes 2026 price outcomes (sections 2 to 5). If 2026 is used as an untouched test period, do not use them for design choices.

## 1. Which features are allowed

"Strict" means that the value was public before 12:00 on D-1.

| Feature | Source | Unit | Observation time | Publication time | Horizon at the auction | Revision policy | Before the auction? | Leakage risk |
|---|---|---|---|---|---|---|---|---|
| Price, D-1 and earlier (all 24 hours) | SMARD 4169 | EUR/MWh | Hours of D-1 | About 12:45 to 13:05 on D-2; later in a decoupling (15:06 on 25 June 2024) | Known | SMARD: later update "möglich" | **Yes** | Low |
| Price, D | SMARD 4169 | EUR/MWh | Hours of D | After 12:45 on D-1 | Target | As above | **No** | It is the target |
| Calendar, holidays, clock change | Computed | none | D | Known in advance | Any | None | **Yes** | None |
| Load forecast for D | SMARD CSV, ENTSO-E 6.1.b | MW or MWh | Hours of D | Deadline 10:00 on D-1 | 12 to 36 h | Must be updated if it changes by at least 10 % | **Yes** by legal deadline | Low to medium: SMARD does not say which vintage it shows |
| Wind + solar forecast for D | SMARD 5097, ENTSO-E 14.1.d | MW or MWh | Hours of D | Deadline 18:00 on D-1 | 12 to 36 h | Day-ahead and intraday are separate series; no freeze rule found | **No** | **High**: look-ahead |
| Wind + solar forecast for D-1 | Same | MW or MWh | Hours of D-1 | Deadline 18:00 on D-2 | Known | As above | **Yes** | Low; vintage unknown |
| Residual load forecast for D | SMARD, load minus wind and solar | MWh | Hours of D | Needs the 18:00 series | 12 to 36 h | As above | **No** | **High** |
| Weather, `_previous_day2` | Open-Meteo Previous Runs | m/s, W/m², °C | Hours of D | Run started at least 48 h before each hour | 48 to 53 h | Archived run | **Yes**, all hours | Low |
| Weather, `_previous_day1` | Same | same | Hours of D | Run started at least 24 h before each hour | 24 to 29 h | Archived run | **Only 00:00 to 06:00 local** | **High** for later hours |
| Weather, no suffix, or Historical Forecast API | Open-Meteo | same | Hours of D | Latest runs | About 0 h | Stitched | **No** | **High** |
| Weather, 00 UTC run of D-1 | dynamical.org, or Open-Meteo Single Runs | same | Hours of D | About 04 to 06 UTC on D-1 for global models | About 22 to 47 h | Archived run | **Yes** | Low; data not downloaded here |
| Gas, coal, CO2, last settlement of D-2 or earlier | Exchange settlements (repository file `data/fuel_daily.csv`) | EUR/MWh, per t | Trading day | Evening of the trading day [search only] | Known | Not checked | **Yes** if dated D-2 or earlier | Medium: D-1 settlement comes after the auction; check weekends |
| Generation outages, as known at 12:00 on D-1 | ENTSO-E 15.1, REMIT messages | MW | Event window | Within 1 h of the decision or change | Varies | Updated continuously | **Yes, only with message timestamps** | **High** if the final state is used |
| Actual load, wind, solar | SMARD, ENTSO-E | MWh | Past hours | Load: within 1 h | Known | Revised later | D-2: **yes**. D-1: morning hours only | Medium: revised values |

**Rule for the strict setting.** Allowed: lagged prices, calendar, load forecast for D, wind and solar forecast for D-1 and earlier, archived weather with a run start that passes the check in section 7, fuel prices up to D-2. Excluded: the wind and solar forecast for D and everything computed from it.

## 2. Load, wind and solar forecasts

### Deadlines

Commission Regulation (EU) 543/2013, as adopted [opened]:

- Load forecast, Art. 6(2)(b): "shall be published no later than two hours before the gate closure of the day-ahead market in the bidding zone and be updated when significant changes occur". With gate closure at 12:00, this is 10:00 on D-1. <https://www.legislation.gov.uk/eur/2013/543/article/6/adopted>
- Wind and solar forecast, Art. 14(2)(d): "shall be published no later than 18.00 Brussels time, one day before actual delivery takes place. The information shall be regularly updated and published during intra-day trading with at least one update to be published at 8.00 Brussels time on the day of actual delivery." <https://www.legislation.gov.uk/eur/2013/543/article/14/adopted>

EUR-Lex returned an empty page to our tools, so the UK archive of the text as adopted by the EU was used. Later EU amendments were not checked.

SMARD repeats both deadlines in its user guide of April 2026 [opened], <https://www.smard.de/resource/blob/220052/9d526adf4b948599da4a956dfae6dab9/smard-benutzerhandbuch-04-2026-data.pdf>:

- Load (p. 52): "Die Daten werden spätestens zwei Stunden vor Handelsschluss der vortägigen Strombörse an die ENTSO-E Transparenzplattform übermittelt. Eine nachträgliche Aktualisierung der veröffentlichten Daten ist erforderlich, wenn sich die Werte um mindestens 10 % verändern."
- Wind and solar (p. 41): "Die Daten werden spätestens bis 18.00 Uhr des Vortages an die ENTSO-E Transparenzplattform übermittelt."

18:00 is a deadline, not a measured time. A 2026 benchmark that takes a snapshot every day before the auction says: "No TSO in France or Germany publishes a day-ahead wind or solar forecast before the gate (RTE at 16:15, the German TSOs at 18:00 on D − 1)" [opened], <https://arxiv.org/pdf/2611.07784>. The README statement "at about 18:00, after the noon auction" is therefore supported. The load forecast in the same data set is not affected by this problem.

### First or latest vintage?

- SMARD follows ENTSO-E: "In Abhängigkeit davon, ob die ÜNB die Transparenzdaten auf der ENTSO-E Transparenzplattform aktualisieren, werden auch die Zeitreihen auf SMARD angepasst", and "Grundsätzlich gibt es hierfür keinen festen Revisionsprozess" (user guide, section 1.3) [opened].
- So the value on SMARD today is the latest one SMARD holds. It is not guaranteed to be the first one [inferred].
- For load, an update after 10:00, or even after 12:00, is possible when a value changes by at least 10 %. ENTSO-E gives the same threshold: "A major change represents a change of at least 10% of the total load forecast in one market time unit" [opened], <https://eepublicdownloads.entsoe.eu/clean-documents/mc-documents/transparency-platform/MOP/DetailedDescriptionDocument.pdf>.
- For wind and solar, SMARD has a separate intraday category, described in May 2023 [opened], <https://www.smard.de/en/new-on-smard-intraday-generation-forecasts-210554>. This suggests that intraday updates do not overwrite the day-ahead series [inferred]. The guide says "Eine nachträgliche Aktualisierung ... ist nicht vorgesehen" for total scheduled generation, but has no such sentence for wind and solar.

### Archive of vintages

No public archive of vintages for the German series was found. The benchmark above stores its own daily snapshots, starting in October 2026. netztransparenz.de keeps a separate TSO forecast of wind and solar "until 15.12.2022", but only after "deduction of the directly marketed" volumes, so it is not the national total [opened], <https://netztransparenz.de/en/Renewable-energies-and-levies/Voluntary-publications/Wind-and-solar-energy-forecast-until-15122022>.

## 3. Auction timetable

| Period | Order book closes | Preliminary results | Final results | Source |
|---|---|---|---|---|
| 2019 document | 12:00 | 12:45 | 12:57 | [EPEX SPOT, 2 July 2019](https://www.epexspot.com/sites/default/files/download_center_files/Day-Ahead%20MRC%20Processes%20(02.07.2019).pdf) [opened] |
| Applicable from 3 November 2026 | 12:00 | 12:55 | about 13:05 | [SDAC Fallback Manual v1.5](https://www.epexspot.com/sites/default/files/download_center_files/sdac-fallback-manual.pdf) [opened] |

- The current manual says: "Preliminary publication of the results can never take place before 12:55", and the latest time for coupled results is 14:20. After a full decoupling, local results follow "typically, between 14:45 and 15:00".
- Prices for all 24 hours of D-1 are fixed in the auction held on D-2. They are known almost a full day before the auction for D closes. Using them is safe, also after a decoupling.
- Intermediate changes of the publication time between 2019 and 2026 were not traced.

## 4. 15-minute products since 1 October 2025

- Planned for 11 June 2025, then moved "to 30 September 2025, first trading date, for delivery date 1 October 2025" because of "the non-technical readiness of some parties" [opened], [SDAC note, 14 May 2025](https://gme.mercatoelettrico.org/Portals/0/Documents/en-US/20250513_SDAC%2015-Minute%20Market%20Time%20Unit%20(MTU)%20Go-Live%20Date.pdf).
- It went live on that date. SMARD: "Since 1 October 2025, the day-ahead market has traded on a 15-minute basis" [opened], <https://www.smard.de/en/15-minute-wholesale-prices-available-218078>. SMARD had technical problems at first and corrected the data by 10 October 2025.
- NEMOs publish the 60-minute index as a "strict (arithmetic) average of 15' MTU clearing prices" [opened], <https://www.nemo-committee.eu/assets/files/mccg-on-sdac-15-min-mtu-q+a-document.pdf>.
- SMARD: "Bei den Großhandelspreisen werden je nach gewählter Auflösung Mittelwerte für die Daten berechnet" (user guide, on the map view) [opened].
- [tested] In four weeks (from 29 September 2025, 6 October 2025, 4 May 2026 and 21 December 2026) the SMARD hourly price equals the mean of the four quarter-hours, within rounding (0.005).

**Consequence.** From 1 October 2025 the "hourly price" is an average, not a price that cleared. It hides part of the extremes [tested]:

| Day | Hourly extreme | Quarter-hour extreme |
|---|---|---|
| 26 April 2026 | -413.77 | -480.01 |
| 1 May 2026 | -499.00 | -499.99 |
| 24 June 2026 | 665.82 | 747.10 |

Thresholds and counts of extreme hours are not fully comparable before and after this date.

## 5. Other changes in the market

| Date | Change | Status |
|---|---|---|
| 1 Oct 2018 | Germany/Luxembourg and Austria become separate zones. "Up until then, Austria was part of a single bidding zone with Germany and Luxembourg" ([SMARD](https://www.smard.de/page/en/wiki-article/5884/204550/congestion-management-scheme-at-the-border-with-austria)) | [opened] |
| 10 May 2022 | Maximum price raised by 1,000 to 4,000 EUR/MWh, after 2,712.99 and 2,987.78 EUR/MWh in France on 4 April 2022 ([HUPX](https://hupx.hu/2022/04/11/harmonised-maximum-clearing-price-sdac-be-set-4000-eurmwh-10th-may)) | [opened] |
| 20 Sep 2022 | **The planned rise to 5,000 did not happen**: "the maximum clearing price will not be increased and will stay at 4,000 EUR/MWh" ([EPEX SPOT](https://www.epexspot.com/en/news/no-changes-harmonised-maximum-clearing-price-sdac-20-september-it-remains-4000-eurmwh)) | [opened] |
| 1 Dec 2022 to 30 Jun 2023 | EU cap of 180 EUR/MWh on *revenues* of some producers (Reg. 2022/1854, Art. 6 to 8, [text](https://eur-lex.europa.eu/eli/reg/2022/1854/oj), read through an archive copy). It is not a cap on the auction price | [opened] |
| Jan 2023 | New ACER method for price limits, still 4,000 and -500 ([ACER 01/2023](https://www.acer.europa.eu/sites/default/files/documents/Individual%20Decisions/ACER%20Decision%2001-2023%20on%20HMMCP%20SDAC.pdf)) | [opened] |
| 15 Apr 2023 | Last three nuclear plants shut down ([World Nuclear News](https://www.world-nuclear-news.org/Articles/A-guide-The-end-of-Germany%E2%80%99s-nuclear-power)) | [opened] |
| 25 Feb 2025 | EEG § 51: for new plants, support is zero in every period with a negative price ([law](https://www.gesetze-im-internet.de/eeg_2014/__51.html), [version history](https://www.buzer.de/51_EEG_2023.htm)). Exceptions remain below 100 kW until a smart meter is installed | [opened] |
| 1 Oct 2025 | 15-minute products (section 4) | [opened] |
| 28 May 2026 (trading), 29 May 2026 (delivery) | **Minimum price lowered from -500 to -600 EUR/MWh** ([NEMO Committee](https://www.nemo-committee.eu/assets/files/harmonised-minimum-clearing-price-for-sdac-to-be-set-to-600-eur-per-mwh-starting-from-the-28th-may-2026-(trading-date).pdf)) | [opened] |

Notes:

- The maximum price moved 3,000 to 4,000 and stayed there. No source shows a 5,000 limit in force. Under the 2026 method the next step would be 4,500 (steps of 500, [ACER 02/2026, Annex I](https://www.acer.europa.eu/sites/default/files/documents/Individual%20Decisions_annex/ACER-Decision-02-2026-AnnexI.pdf)) [opened].
- EEG § 51 before 25 February 2025, by commissioning date [opened, trade source, <https://www.next-kraftwerke.de/wissen/6-stunden-regel>]: 2016 to 2020, six negative hours in a row; 2021 to 2022, four hours; 2023 to 24 February 2025, four hours in 2023, three in 2024 and 2025, two in 2026, one from 2027. Older plants keep their own rule, so the effect on bids is gradual [inferred].
- 2026 price level: SMARD reports a Q2 2026 average of 95.21 EUR/MWh, 36.5 % above Q2 2025, mainly because gas prices were about 25 % higher ([Q2 2026](https://www.smard.de/page/en/topic-article/5892/221078/slight-increase-in-generation-and-consumption)). The Q1 report links the gas price rise in March to the conflict in Iran ([Q1 2026](https://www.smard.de/page/en/topic-article/5892/220422/net-export-of-electricity-in-the-first-quarter)) [opened].
- Highest price of Q2 2026: 747.10 EUR/MWh on 24 June, 20:45 to 21:00, in a heatwave. SMARD names cooling demand, falling solar output in the evening and little wind [opened].
- Lowest: -500.00 in the SMARD table, on 1 May 2026, with an "almost cloudless" sky over Europe and a public holiday [opened].

## 6. What the sources say about single events

Hourly prices are from the SMARD API [tested].

**26 June 2024 (auction of 25 June): the spike is not in the SMARD data.** The highest hour in SMARD, and in `data/DE_RECENT.csv`, is 134.39 EUR/MWh. SMARD explains: "resulting in an increase in prices up to as much as €2,325.83/MWh. These prices were not visible on the SMARD website as, because of the problems on EPEX Spot, the German prices on the EXAA and Nord Pool exchanges (which were not affected) were shown" [opened], <https://smard.de/page/en/topic-article/5892/213898>. EPEX SPOT gives the cause: a technical issue in its trading system "following the deployment of a feature upgrade", which led to partial decoupling at 13:05 [opened], [report of 10 July 2024](https://epexspot.com/sites/default/files/download_center_files/240710_Update%20on%20Market%20Incident%20of%2025%20June%202024.pdf). This event cannot be used as an extreme in this study, and no market data could have announced it before the auction [inferred].

**6 November 2024 (820.11) and 11 to 12 December 2024 (445.08 and 936.28).** Bundesnetzagentur and Bundeskartellamt: "During these periods of extremely low wind and solar generation ... high demand coincided at times with a low supply of renewable energies". About 4.5 GW (6 November) and 3.4 GW (12 December) of market capacity was left from 17:00 to 18:00. No breach of competition law was found. "In some cases the observed prices significantly exceeded the generating costs of even very expensive power plants" [opened], [study summary, 2025](https://www.bundesnetzagentur.de/DE/Fachthemen/ElektrizitaetundGas/Aktuelles/Strompreis/Preisspitzen_Untersuchung_e.html).

**20 January 2025 (583.40, 17:00 to 18:00).** SMARD: "one of the above-mentioned phases with very low wind and solar generation" [opened], <https://www.smard.de/page/en/topic-article/5892/216894/record-highs-for-solar-and-gas>.

**2 July 2023 (-500.00, 14:00 to 15:00, a Sunday).** SMARD: "generation from renewables alone (49.5 GWh) was higher than electricity consumption (43.6 GWh)" [opened], <https://www.smard.de/page/en/topic-article/5892/211754/the-electricity-market-in-2023>. The price was at the lower limit, so the value is censored [inferred].

**11 May 2025 (-250.32, 13:00 to 14:00, a Sunday).** pv magazine: "PV and wind power plants caused a significant oversupply on May 11" [opened], <https://www.pv-magazine.com/2025/05/14/net-electricity-prices-for-end-customers-fall-below-zero>. No official explanation of this day was found.

## 7. Archived weather forecasts

### What the Open-Meteo suffixes mean

The documentation says that `_previous_day1` "returns the value predicted 24 hours before valid time; _previous_day2 returns 48 hours before" [opened], <https://open-meteo.com/en/docs/previous-runs-api>.

We checked which run is used, by comparing one day (16 November 2026) with the Single Runs API [tested]. For `icon_global` and `gfs_global`, the value comes from the latest 6-hourly run that started at least 24 h (or 48 h) before each valid hour, so the lead is 24 to 29 h or 48 to 53 h. `ecmwf_ifs025` matched the same pattern at the 3-hourly steps. The check for `icon_eu` did not finish.

The suffix is relative to **each valid hour**, not to the auction. A run is usable only if it was *published* before the auction. Open-Meteo gives "typically 4–6 hours for global models" after the start of the run [opened], <https://open-meteo.com/en/docs/single-runs-api>.

| Hour of D (local start) | `_previous_day1` | `_previous_day2` |
|---|---|---|
| 00 to 06 | 00 UTC run of D-1 or earlier: usable | Usable |
| 07 to 12 | 06 UTC run of D-1 in most cases, published at about 10 to 12 UTC: **not guaranteed** | Usable |
| 13 to 23 (14 to 23 in summer time) | Run started at 12 UTC on D-1 or later, after the auction: **leaks** | Usable |

**Only `_previous_day2` is safe for all 24 hours.** Its latest run starts at 18 UTC on D-2 (21 UTC for 3-hourly models), and is public hours before 12:00 on D-1 [inferred]. Use it for every hour. Request data in one time zone and handle the clock change with care.

### Coverage

Non-null hours at 52.5 N, 10 E for one day in each month [tested]. "yes" means 24 of 24 hours.

| Model | Variable with `_previous_day2` | Jun 2022 | Jun 2023 | Feb 2024 (15th) | Jan 2025 | Nov 2026 |
|---|---|---|---|---|---|---|
| icon_seamless | temperature_2m | no | no | yes | yes | yes |
| | shortwave_radiation, wind_speed_10m | no | no | yes | yes | yes |
| | wind_speed_80m / 100m / 120m | no | no | no | yes | yes |
| gfs_seamless | temperature_2m | **yes** | **yes** | yes | yes | yes |
| | shortwave_radiation, wind_speed_10m | no | no | yes | yes | yes |
| | wind_speed_80m / 100m / 120m | no | no | no | yes | yes |
| ecmwf_ifs025 | temperature_2m, wind_speed_10m | no | no | yes | yes | yes |
| | shortwave_radiation | no | no | no | yes | yes |
| | wind_speed_80m / 100m / 120m | no | no | no | yes | yes |

First non-null hour of `_previous_day2` in 2024 (UTC) [tested]:

| Model | temperature, 10 m wind | radiation | 80 to 120 m wind |
|---|---|---|---|
| icon_seamless | 20 Jan 12:00 | 20 Jan 12:00 | 17 Feb 12:00 |
| gfs_seamless | 20 Jan 12:00 (temperature: see below) | 20 Jan 12:00 | 17 Feb 06:00 |
| ecmwf_ifs025 | 5 Feb 00:00 | 7 Mar 16:00 | 7 Mar 18:00 |

From April to December 2024 these series had no missing hour. GFS temperature "extends back to March 2021" according to the documentation; our calls confirm June 2022 and June 2023, but the query from January 2024 returned values only from 20 January, so there is a gap in early January 2024.

Variables without a suffix exist earlier (for example ICON in June 2023), but they come from the latest runs. They leak and must not be used.

**Licence and limits** [opened], <https://open-meteo.com/en/terms>: free for non-commercial use, data under CC BY 4.0, "Less than 10'000 API calls per day, 5'000 per hour and 600 per minute". Long requests were slow in our test (about 11 s for three months of one variable).

### Longer archives

| Archive | Runs | From | Wind 100 m and radiation | Licence |
|---|---|---|---|---|
| [dynamical.org ECMWF IFS ENS](https://dynamical.org/catalog/ecmwf-ifs-ens-forecast-15-day-0-25-degree/) | 00 UTC, 51 members, 3-hourly | 15 Oct 2020 | yes | CC BY 4.0 and ECMWF terms |
| [dynamical.org NOAA GFS](https://dynamical.org/catalog/noaa-gfs-forecast/) | every 6 h, hourly steps | 1 May 2021 | yes | CC BY 4.0 |
| [Open-Meteo Single Runs](https://open-meteo.com/en/docs/single-runs-api) | by run start | ECMWF HRES from March 2024, most models from 2 April 2026 | yes | as above |

The catalogue pages were opened; no data were downloaded from dynamical.org. These archives are the better choice for a long training period, because the run can be chosen directly: the 00 UTC run of D-1 is newer than `_previous_day2`, and the history starts more than three years earlier. The exact release time of the 00 UTC ensemble was not verified.

## 8. Fuel prices and outages

- **Gas, coal, CO2.** Settlement prices are set in the late afternoon: about 17:00 for TTF and 17:15 for EUA on ICE [search only]. The settlement of D-1 is therefore not known at 12:00 on D-1. Use D-2 or the last trading day before it. The origin of `data/fuel_daily.csv` was not checked.
- **Outages.** Art. 15(2) of Regulation 543/2013: planned outages "no later than one hour after the decision", changes in actual availability "no later than one hour after the change" [opened], <https://www.legislation.gov.uk/eur/2013/543/article/15/adopted>. A correct feature needs the state of all messages at 12:00 on D-1. Whether ENTSO-E or EEX offers the full history of message versions for free was not verified.

## 9. What could not be verified

1. The real publication times, day by day, of the German load forecast and of the wind and solar forecast. Only deadlines and one third-party statement were found.
2. How often the German load forecast was changed after 10:00 or after 12:00, and whether SMARD shows the first or a later version.
3. Whether the SMARD day-ahead wind and solar series is ever overwritten. A comparison with Energy-Charts failed because its API timed out.
4. ENTSO-E pages on file extracts, update times and versions (HTTP 400 and 403).
5. Later EU amendments of Regulation 543/2013 (EUR-Lex returned an empty page).
6. Changes of the result publication time between 2019 and 2026.
7. German crisis laws of 2022 and 2023 (electricity price brake) and their effect on bids.
8. Settlement times of gas and CO2 on the exchange pages, and the source of the repository's fuel file.
9. Price limits after May 2026: no later change was found, but there was no full search.
10. The run used by `_previous_day1` and `_previous_day2` outside the one tested day, and for the `_seamless` model mixes.
11. Access to, and quality of, the dynamical.org archives.
