# Can ready-made AI models predict electricity prices?

Every day at around noon, an auction sets the German electricity price for each hour of the next day. The standard forecasting models
are trained on past German prices and re-trained all the time. **This project asks whether pretrained AI models, never
trained on German prices, can do better.**

**Short answer: yes.** In the final test on 2026, the average of two pretrained models had a 28% lower error than LEAR, the standard
model. The models and rules were fixed before any 2026 score, and the test was scored once.

![Average error of every model in 2024 and 2025](results/DE_RECENT/figures/paper_style/20_ranking.png)

**Where to start**
- [notebooks/00_full_story.ipynb](notebooks/00_full_story.ipynb): the whole project step by step, in simple language
- [METHODOLOGY.md](METHODOLOGY.md): the formulas, statistics and all results
- [TEST_PLAN_2026.md](TEST_PLAN_2026.md): the rules of the final test, published before any 2026 score

## The story

1. **The original question was about training.** Does fine-tuning Chronos-2, a pretrained time-series model, improve its German
   price forecasts?
2. **Good inputs mattered most.** Adding the demand, wind and solar forecasts cut Chronos-2's error by 38%. Without any
   training on German prices, it then beat the classic models.
3. **Fine-tuning gave no clear gain.** With 3 months of data it got worse. With 12 or 48 months, nothing clearly changed.
4. **A second, different model helped.** TabPFN-2 is a pretrained model for tables. The simple average of both misses 19% (2024)
   and 22% (2025) less than LEAR, the standard model.
5. **So a new exam was needed.** The 2025 results had guided these choices, so 2025 could no longer be the final test. The
   models were frozen, the rules were published, and 2026 was scored once.
6. **The result held.** 2026 was harder for every model, but the average again beat LEAR, in all 12 months.

## Final test on 2026

1 January to 26 December 2026: 360 days, none left out. Mean absolute error (MAE) in €/MWh. Lower is better.

| Model | MAE | On the 5% highest prices | On negative prices |
|---|---|---|---|
| Naive | 39.94 | 98.94 | 44.52 |
| LEAR, re-trained weekly | 19.03 | 67.86 | 25.38 |
| LEAR, re-trained daily | 18.48 | 65.46 | 24.60 |
| DNN | 16.28 | 62.22 | 22.28 |
| Chronos-2, zero-shot | 15.04 | 58.36 | 22.76 |
| TabPFN-2, zero-shot | 14.26 | 56.12 | **13.60** |
| **50/50 average of Chronos-2 and TabPFN-2** | **13.74** | **53.87** | 17.48 |

| Planned comparison | Lower error by | 95% interval of the gain (€/MWh) | DM p-value | Months won | Result |
|---|---|---|---|---|---|
| **Main: the average beats LEAR** | 27.8% | 4.23 to 6.36 | < 0.0001 | 12/12 | **Yes** |
| TabPFN-2 beats LEAR | 25.1% | 3.59 to 5.78 | < 0.0001 | 12/12 | Yes |
| Chronos-2 beats LEAR | 20.9% | 2.80 to 5.28 | < 0.0001 | 10/12 | Yes |
| The average beats TabPFN-2 alone | 3.7% | 0.02 to 1.33 | 0.036 | 7/12 | Yes, narrowly |
| TabPFN-2 beats Chronos-2 | 5.2% | −0.50 to 1.64 | 0.060 | 8/12 | No clear difference |
| Extra check: the average beats LEAR re-trained daily | 25.7% | 3.77 to 5.71 | < 0.0001 | 12/12 | Yes |

- **The DNN was the best classic model in 2026.** The average's error is about 16% lower than the DNN's. This comparison was not in the
  plan, so its significance was not tested.
- **The average is not best everywhere.** On negative prices, TabPFN-2 alone did better.
- **The 80% range** of the average contained the real price 80.2% of the time. For Chronos-2 alone it was 73.4%, so its range is too narrow.

The rules are in [TEST_PLAN_2026.md](TEST_PLAN_2026.md), and the raw scores in
[results/DE_RECENT/final_test_2026](results/DE_RECENT/final_test_2026).

## Results on 2024 and 2025

Mean absolute error (MAE) in €/MWh. Lower is better.

| Model | Trained on German prices? | 2024 | 2025 |
|---|---|---|---|
| Naive (copy yesterday or last week) | No | 27.30 | 27.46 |
| DNN (neural network) | Yes, re-trained weekly | 13.03 | 12.36 |
| LEAR (24 LASSO regressions, average of 4 windows) | Yes, re-trained weekly | 12.37 | 12.42 |
| Chronos-2, zero-shot | No | 10.82 | 10.84 |
| TabPFN-2, zero-shot | No, past days are only shown as examples | 10.50 | 9.77 |
| **50/50 average of Chronos-2 and TabPFN-2 (final choice)** | No | **9.97** | **9.66** |

A model **beats** another only if its MAE is lower, the one-sided Diebold–Mariano test gives p < 0.05, **and** the 95% interval from
resampling whole weeks is above zero. By this rule:
- Chronos-2, TabPFN-2 and their average each beat LEAR in both years.
- The average beats TabPFN-2 alone in 2024, but not clearly in 2025.
- LEAR and the DNN show no clear difference.

**Also tested and left out:** fine-tuning, gas, coal and CO₂ prices, averaging Chronos-2 with LEAR or the DNN, and a shorter or longer
history. Details are in [METHODOLOGY.md](METHODOLOGY.md).

## The original hypotheses

Written before the first runs, for Chronos-2 with 2025 as the test year. The wording is unchanged.

| Hypothesis | Outcome |
|---|---|
| **H1.** Adding load and wind/solar forecasts as covariates improves zero-shot Chronos-2, most on high-renewable hours. | **Supported.** Error down 38% overall and 45% in high-renewable hours |
| **H2.** Zero-shot Chronos-2 with covariates is within ~5% of LEAR on MAE, without any training. | **Supported, and exceeded.** 13% better than LEAR |
| **H3.** Fine-tuning on 3 months does not help or hurts. With 4 years it helps a little, mostly on normal hours; crisis years in that window may limit the gain or hurt calibration. | **Half supported.** 3 months hurt, but 4 years brought no gain |
| **H4.** Zero-shot forecasts fall when the wind/solar forecast rises (correct sign). Fine-tuning brings the response closer to the observed price–renewables relationship. | **Not tested yet** |

## Data

Hourly data from SMARD, the platform of the German regulator (CC BY 4.0), from October 2018. Three series: `price` (day-ahead, €/MWh),
`load_fc` (demand forecast, MW) and `res_fc` (wind + solar forecast, MW).

| Years | Role |
|---|---|
| Oct 2018 – 2022 | History the models can learn from |
| 2023 | Choice of the DNN settings |
| 2024 and 2025 | Comparing models and testing ideas. 2024 also decided the number of fine-tuning steps |
| **2026** | **Final test, scored once** |

**Why Germany?** It has a lot of wind and solar power, many hours with negative prices, and good open data. That makes it a hard and
interesting market to predict.

The code can also run on the older epftoolbox benchmark (Germany, 2012–2017) with `--market DE`. No results are reported for it here.

## Limitations

- **Small look-ahead.** SMARD publishes the wind and solar forecast at about 18:00 on the day before, after the noon auction. All models
  except the naive one use it, so real-world errors would be clearly higher. For Chronos-2 in 2026, the error was 61% higher without this
  forecast, and 21% higher with weather forecasts that were available before the auction. The average of both models was not tested this way.
- **Weekly re-training.** LEAR and the DNN are re-trained weekly, while the best-practice guide asks for daily. The 2026 test also
  includes a LEAR re-trained daily, which the average beat too. The DNN is a lighter version of the published one.
- **Fine-tuning** was tested with one method (LoRA), one learning rate and one random seed, on 2025 only. The number of steps was chosen on Mondays only.
- **Pretraining data.** Chronos-2 may have seen 2024 prices during its pretraining. This cannot affect 2026.
- **One market**, with hourly prices, although the auction moved to 15-minute products in October 2025.
- The battery test is simplified: charging is not forced to happen before discharging.

## Extension: can extreme prices be seen coming?

A follow-up study in [research/extreme_prices](research/extreme_prices/README.md) asks whether very high and negative prices can at least be flagged the day before. In short:
- With data available before the auction, an alarm caught 50 of the 52 high-price days of 2026, but it also warned on 59 other days.
- None of eight planned refinements (trained classifiers, tail theory, regime models and others) clearly beat its simple alternative.
- It also measured the look-ahead named above. Without the late wind and solar forecast, the 2026 error of Chronos-2 is 24.2 instead of 15.0 €/MWh. With archived weather forecasts it is 18.2.

## Next steps

- Test H4: do the forecasts react to more wind and sun as the real market does?
- Try other markets, 15-minute prices, and fuel prices in TabPFN-2. Any new idea will need a later year to be tested.

---

## Project layout

```
src/epf/
  config.py         paths, date split per dataset, shared settings
  smard.py          SMARD API and CSV loader, clock-change handling
  data.py           dataset loading, data checks, day x hour matrices
  forecasts.py      one forecast format for every model (day, hour, point, q0.1..q0.9, actual)
  baselines.py      naive and LEAR
  chronos_model.py  Chronos-2 zero-shot inference and LoRA fine-tuning
  metrics.py        MAE, rMAE, RMSE, CRPS, coverage, regimes, Diebold-Mariano test
  experiments.py    merit-order response, battery backtest
  plots.py          figures of the first study
  figstyle.py       figure style of the whole project, after the Chronos-2 paper
scripts/            01 to 15, see "Run order"
notebooks/          00 is the full story; 01 to 06 are the first study; 07 and 08 run TabPFN-2 on Kaggle
results/DE_RECENT/  forecasts, checks, tables and figures
tests/              22 checks on tiny examples, fake SMARD files and a fake SMARD server
```

## Run it yourself: VS Code + GitHub + Colab

You write and edit code in **VS Code** on your laptop, push it to **GitHub**, and run the GPU steps on **Colab**, which pulls the code from GitHub. The Colab machine cannot see files on your laptop, which is why GitHub sits in the middle.

### 1. Set up locally (VS Code, once)

```bash
# in VS Code: File > Open Folder > epf-foundation-models, then open a terminal (Ctrl+`)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q                          # 22 tests should pass
```

Optional smoke test of the CPU steps on fake data (keeps real results untouched):

```bash
EPF_DATA=/tmp/smoke/data EPF_RESULTS=/tmp/smoke/results python scripts/01_prepare_data.py --market DE_SYNTH
EPF_DATA=/tmp/smoke/data EPF_RESULTS=/tmp/smoke/results python scripts/02_baselines.py --market DE_SYNTH --recalibrate-every 30
```

### 2. Download the SMARD load forecast (once)

The price and wind/solar forecast are downloaded automatically from the SMARD API. The load forecast needs a manual download because its API filter is not in SMARD's public documentation.

1. Go to [smard.de](https://www.smard.de) → Data download → Electricity consumption → **Forecasted consumption** → Germany → resolution **hour** → CSV.
2. Download **4 files** of up to 2 years each, covering **1 Oct 2018 – 31 Dec 2025**.
3. Put them in Google Drive at `MyDrive/epf_project/data/smard/load_forecast/`.

### 3. Put the code on GitHub (once)

Create an empty **public** repo called `epf-foundation-models` on github.com (a private repo needs a token to clone from Colab). Then:

```bash
git init
git add .
git commit -m "EPF foundation model project"
git branch -M main
git remote add origin https://github.com/ROUSenghak/epf-foundation-models.git
git push -u origin main
```

After any later change: `git add . && git commit -m "..." && git push`, then re-run cell 3 of the notebook (it does `git pull`).

### 4. Run on a GPU: pick one

**Option A: Colab in the browser (simplest)**
1. Go to colab.research.google.com → File → Open notebook → GitHub tab → paste your repo URL → open `notebooks/colab_run.ipynb`.
2. Runtime → Change runtime type → **T4 GPU** → Save.
3. Run the cells top to bottom. Allow Google Drive access when asked: results are saved to `MyDrive/epf_project/`.

**Option B: Colab inside VS Code**
1. In VS Code, Extensions (Ctrl+Shift+X) → search **Colab** (publisher: Google) → Install (accept the Jupyter extension if prompted).
2. Open `notebooks/colab_run.ipynb` → **Select Kernel** (top right) → **Colab** → **New Colab Server** → **GPU** → **T4** → give it a name → sign in with Google.
3. Run the cells. If Drive mounting does not work in the extension, results stay on the Colab machine; the last cell zips them for download, or run that cell from the browser version.

**Free Colab limits:** sessions can disconnect after idle time or a few hours, and a GPU is not always available. Results go to Drive as each step finishes, so you can resume. Run fine-tuning one size at a time if needed (`--months 48`).

## Run order

**First study: does fine-tuning help?** Here 2024 is the validation year, 2025 is the test year, and LEAR uses a single 728-day window.

| Step | Script | Where | Output |
|---|---|---|---|
| 1 | `01_prepare_data.py` | CPU | data checks, first figures |
| 2 | `02_baselines.py` | CPU | naive and LEAR (one window) |
| 3 | `03_chronos_zero_shot.py` | GPU | Chronos-2, with and without covariates |
| 4 | `04_chronos_finetune.py --quick`, then without `--quick` | GPU, several hours | 3 fine-tuned forecasts, step-selection log |
| 5 | `05_experiments.py` | GPU | battery and merit-order tests |
| 6 | `06_report.py` | CPU | tables, p-values, figures |

**Main study: which model is best?**

| Step | Script | Where | Output |
|---|---|---|---|
| 7 | `09_dnn.py tune`, then `forecast 2024 2025` | CPU | DNN settings from 2023, DNN forecasts |
| 8 | `11_lear_4windows.py 2024 2025` | CPU | LEAR, average of 4 windows |
| 9 | `13_test_year.py forecast 2024` | CPU or GPU | naive and Chronos-2 for 2024 (2025 comes from steps 2 and 3) |
| 10 | `notebooks/07_kaggle_tabpfn.ipynb` | Kaggle, 2 GPUs, ~11 h | TabPFN-2 forecasts |
| 11 | `10_compare_models.py` | CPU | the results above |
| 12 | `07_story_plots.py`, `08_price_landscape.py`, `14_more_plots.py`, `15_stage_plots.py`, then `20_paper_style.py`, `21_paper_style_story.py` | CPU | figures; the last two draw them in the style used here |

**Final test on 2026:** `12_build_test_year.py`, `notebooks/08_kaggle_tabpfn_2026.ipynb`, then the commands at the top of
`13_test_year.py`.

**Troubleshooting**
- *CUDA out of memory* during fine-tuning: add `--batch-size 48`.
- *Short on time*: `--max-steps 1000`, or run one size at a time (`--months 48` first: the merit-order test needs it).
- *"LoRA needs peft"*: run `pip install peft`. Without it, Chronos silently switches to full fine-tuning.
- *A day without 24 rows*: the data step stops on purpose; check daylight-saving handling before continuing.
- *No CSV found for load forecast*: re-export the CSVs from smard.de with resolution "hour"; check the column.

## References

- Lago, Marcjasz, De Schutter, Weron (2021). Forecasting day-ahead electricity prices: a review of state-of-the-art algorithms, best practices and an open-access benchmark. Applied Energy. Data: https://zenodo.org/records/4624805
- Ansari et al. (2025). Chronos-2: From Univariate to Universal Forecasting. arXiv:2510.15821. Code: https://github.com/amazon-science/chronos-forecasting
- Uniejewski, Weron, Ziel (2018). Variance stabilizing transformations for electricity spot price forecasting. IEEE Trans. Power Systems.
- Hollmann et al. (2025). Accurate predictions on small data with a tabular foundation model. Nature. (TabPFN-2)
- Lipiecki, Weron (2026). Foundation models for electricity price forecasting and battery arbitrage. arXiv:2609.00089.

Built with PriorLabs-TabPFN.
