# When does fine-tuning help? Foundation models for day-ahead electricity prices

A prototype that tests whether fine-tuning **Chronos-2** improves German day-ahead price forecasts over zero-shot use, and on which hours (spikes, negative prices, peak, high wind and solar).

## Datasets

| Dataset | Period | Role | Split |
|---|---|---|---|
| **DE_RECENT** (SMARD, CC BY 4.0) | Oct 2018 – Dec 2025 | Main study | Train 2019–2023, validation 2024, test 2025 |
| **DE** (epftoolbox benchmark) | Jan 2012 – Dec 2017 | Check against published results | Train ≤2015, validation 2016, test 2017 |

Three columns in both: `price` (day-ahead, EUR/MWh), `load_fc` (forecasted consumption, MW), `res_fc` (wind + solar forecast, MW).

**Why Germany.** Most renewables, most negative prices, clearest merit-order effect.

**Why recent data as the main study.** The crisis (2021–2023) sits in training, 2025 is unlikely to be in Chronos-2's pretraining data, and the test year reflects today's market. The 2012–2017 benchmark is kept as a check against published LEAR results.

**Caveat.** SMARD states that TSOs submit generation forecasts at 18:00 D−1, after the noon auction. The wind/solar forecast used here is slightly newer than what a trader had at noon; results using it are mildly optimistic.

## Models

| # | Model | Trains on our data? | Why it is there |
|---|---|---|---|
| 1 | Similar-day naive | No | Floor. Denominator of rMAE |
| 2 | LEAR (24 LASSO models, 2-year window) | Yes, re-fitted daily | Standard strong baseline |
| 3 | Chronos-2 zero-shot, price only | No | What pretraining alone gives |
| 4 | Chronos-2 zero-shot + covariates | No | Tests H1 and H2 |
| 5 | Chronos-2 + LoRA, 3 / 12 / 48 months | Yes, once | Few-shot learning curve. Tests H3 |

## Hypotheses (written before running)

- **H1.** Adding load and wind/solar forecasts as covariates improves zero-shot Chronos-2, most on high-renewable hours.
- **H2.** Zero-shot Chronos-2 with covariates is within ~5% of LEAR on MAE, without any training.
- **H3.** Fine-tuning on 3 months does not help or hurts. With 4 years it helps a little, mostly on normal hours; crisis years in that window may limit the gain or hurt calibration.
- **H4.** Zero-shot forecasts fall when the wind/solar forecast rises (correct sign). Fine-tuning brings the response closer to the observed price–renewables relationship.

## Decision rules (set before running)

- A model is **better** only if its MAE is lower **and** the Diebold–Mariano p-value is below 0.05. Otherwise: "no significant difference."
- **H1:** zero-shot with covariates beats price-only zero-shot, overall and on high-renewables hours.
- **H2:** zero-shot with covariates has an MAE within 5% of LEAR's.
- **H3:** fine-tuned beats zero-shot with covariates. Check overall, then each regime.
- **H4:** the forecast falls when the wind/solar forecast rises; response is steeper on high-load days. Compare with the market's OLS slope on the validation year.
- **Calibration:** 80% coverage within roughly 75–85% on normal hours.
- **Business value:** higher battery capture rate (revenue / perfect-foresight revenue).

## Results

The rules for the final test on 2026 were fixed in advance: [TEST_PLAN_2026.md](TEST_PLAN_2026.md).

_Fill in after running: the table from `results/<market>/tables/results.md`, the learning curve, the merit-order plot, the battery capture rates, and which hypotheses held._

---

## Project layout

```
src/epf/
  config.py         paths, date split per dataset, use_market(), shared Chronos settings
  smard.py          SMARD API and CSV loader, clock-change handling (main study data)
  data.py           dataset loading, data checks, day x hour matrices
  forecasts.py      one forecast format for every model (day, hour, point, q0.1..q0.9, actual)
  baselines.py      naive and LEAR
  chronos_model.py  Chronos-2 zero-shot inference and LoRA fine-tuning (chronos-forecasting 3.x)
  metrics.py        MAE, rMAE, RMSE, CRPS, coverage, regimes, Diebold-Mariano test
  experiments.py    merit-order response, battery backtest
  plots.py          all figures
scripts/            01 ... 06, run in order; each takes --market DE_RECENT (default) or DE
notebooks/colab_run.ipynb   runs both datasets on a Colab GPU
tests/              22 checks on tiny examples, fake SMARD files and a fake SMARD server
```

## How the pieces fit: VS Code + GitHub + Colab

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

| Step | Script | Where | Time (free T4) | Output |
|---|---|---|---|---|
| 1 | `01_prepare_data.py` | CPU | 1 min (first run ~5 min: SMARD download) | data checks, 3 EDA figures |
| 2 | `02_baselines.py` | CPU | ~10 min (`--recalibrate-every 7`: ~2 min) | naive, LEAR forecasts |
| 3 | `03_chronos_zero_shot.py` | GPU | ~2 min | 2 zero-shot forecasts |
| 4 | `04_chronos_finetune.py --quick`, then without `--quick` | GPU | 10 min, then ~1–3 h total | 3 fine-tuned forecasts, step-selection log, 48-month model |
| 5 | `05_experiments.py` | GPU | ~5–10 min | battery table, merit-order table and figure |
| 6 | `06_report.py` | CPU | 1 min | results tables, DM p-values, figures |

All scripts default to `--market DE_RECENT`. Pass `--market DE` to run the 2012–2017 check.

**Troubleshooting**
- *CUDA out of memory* during fine-tuning: add `--batch-size 48`.
- *Short on time*: `--max-steps 1000`, or run one size at a time (`--months 48` first: the merit-order test needs it).
- *"LoRA needs peft"*: run `pip install peft`. Without it, Chronos silently switches to full fine-tuning.
- *A day without 24 rows*: the data step stops on purpose; check daylight-saving handling before continuing.
- *No CSV found for load forecast*: re-export the CSVs from smard.de with resolution "hour"; check the column.

## Design choices

Full reasoning and trade-offs are in the plan document. In short:

- **No look-ahead.** Covariates are day-ahead forecasts. The context for day D ends at D–1 23:00. Regime thresholds come from the validation year. The test year is never used to choose anything.
- **Same inputs for zero-shot and fine-tuned models** (85-day context, same covariates), so only the weights differ.
- **LoRA** (rank 8, learning rate 1e-5, 32 windows per batch). For each data size, the number of steps is chosen on the validation year by evaluating every 100 steps up to 2,000 and keeping the best; the model is then re-fitted on data up to the end of validation with that many steps.
- **LEAR** is a compact re-implementation of the epftoolbox model (single 2-year calibration window, no ensemble), to avoid installing epftoolbox and TensorFlow.
- **Metrics:** MAE, rMAE (vs. naive), RMSE, CRPS (2 × average pinball loss over 9 quantiles), 80% interval coverage, one-sided multivariate Diebold–Mariano test. No MAPE (breaks with negative prices).
- **Regimes:** all, peak (weekdays 08–20), off-peak, high-renewables (above P80 of validation-year wind/solar forecast), spike (above P95 of validation-year price), negative.

## Limitations

- The wind/solar forecast from SMARD is published at 18:00 D−1, after the noon auction: results using it are mildly optimistic.
- Hourly forecasts, while the day-ahead market moved to 15-minute products in October 2025.
- One foundation model, one market, LoRA settings mostly at defaults, fine-tuned once.
- The battery rule is simplified (charging is not forced before discharging).
- One test year is a limited sample.

## Next steps (the 6-month plan)

- The 15-minute day-ahead market, on the team's own markets and data.
- Several foundation models compared under the same protocol (TimesFM, Moirai, TiRex, Toto, Chronos-3).
- Richer covariates: gas and CO₂ prices, cross-border flows, outputs of the team's fundamental models.
- Fine-tuning strategies: LoRA vs. full, multi-market training, regular refresh, regularization.
- Probabilistic quality in the tails and combining models (ensembles, quantile averaging).

## References

- Lago, Marcjasz, De Schutter, Weron (2021). Forecasting day-ahead electricity prices: a review of state-of-the-art algorithms, best practices and an open-access benchmark. Applied Energy. Data: https://zenodo.org/records/4624805
- Ansari et al. (2025). Chronos-2: From Univariate to Universal Forecasting. arXiv:2510.15821. Code: https://github.com/amazon-science/chronos-forecasting
- Uniejewski, Weron, Ziel (2018). Variance stabilizing transformations for electricity spot price forecasting. IEEE Trans. Power Systems.
