# When does fine-tuning help? Foundation models for day-ahead electricity prices

A 3-day prototype that tests whether fine-tuning **Chronos-2** improves German day-ahead price forecasts over zero-shot use, and on which hours (spikes, negative prices, peak, high wind and solar).

- **Data:** EPEX-DE from the open-access EPF benchmark (Lago et al., 2021): hourly prices 2012–2017, with day-ahead load and wind + solar forecasts as covariates.
- **Split:** train ≤ 2015, validation 2016 (choosing fine-tuning settings), test 2017 (reported once).
- **Models:** similar-day naive, LEAR, Chronos-2 zero-shot (with and without covariates), Chronos-2 + LoRA on 3 / 12 / 48 months.
- **Extras:** merit-order response test (does the forecast fall when wind + solar rises?) and the value of each forecast for a simple battery.

## Hypotheses (written before running)

- **H1.** Covariates improve zero-shot Chronos-2, most on high wind/solar hours.
- **H2.** Zero-shot Chronos-2 with covariates is within ~5% of LEAR on MAE.
- **H3.** Fine-tuning on 3 months does not help or hurts; on 4 years it helps a little, mostly on normal hours.
- **H4.** Zero-shot forecasts fall when the wind/solar forecast rises; fine-tuning brings the response closer to the market's.

## Results

_Fill in after running: the table from `results/tables/results.md`, the learning curve, the merit-order plot, the battery capture rates, and which hypotheses held._

---

## Project layout

```
src/epf/
  config.py         paths, date split, quantiles, shared Chronos settings
  data.py           download + checks + day x hour matrices (and synthetic data for smoke tests)
  forecasts.py      one forecast format for every model (day, hour, point, q0.1..q0.9, actual)
  baselines.py      naive and LEAR
  chronos_model.py  Chronos-2 zero-shot inference and LoRA fine-tuning (chronos-forecasting 3.x)
  metrics.py        MAE, rMAE, RMSE, CRPS, coverage, regimes, Diebold-Mariano test
  experiments.py    merit-order response, battery backtest
  plots.py          all figures
scripts/            01 ... 06, run in order (see below)
notebooks/colab_run.ipynb   runs everything on a Colab GPU
tests/              checks on tiny examples with known answers
```

## How the pieces fit: VS Code + GitHub + Colab

You write and edit code in **VS Code** on your laptop, push it to **GitHub**, and run the GPU steps on **Colab**, which pulls the code from GitHub. The Colab machine cannot see files on your laptop, which is why GitHub sits in the middle.

### 1. Set up locally (VS Code, once)

```bash
# in VS Code: File > Open Folder > epf-foundation-models, then open a terminal (Ctrl+`)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q                          # 8 tests should pass
```

Optional smoke test of the CPU steps on fake data (keeps real results untouched):

```bash
EPF_DATA=/tmp/smoke/data EPF_RESULTS=/tmp/smoke/results python scripts/01_prepare_data.py --market DE_SYNTH
EPF_DATA=/tmp/smoke/data EPF_RESULTS=/tmp/smoke/results python scripts/02_baselines.py --market DE_SYNTH --recalibrate-every 30
```

### 2. Put the code on GitHub (once)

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

### 3. Run on a GPU: pick one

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
| 1 | `01_prepare_data.py` | CPU | 1 min | data checks, 3 EDA figures |
| 2 | `02_baselines.py` | CPU | ~10 min (`--recalibrate-every 7`: ~2 min) | naive, LEAR forecasts |
| 3 | `03_chronos_zero_shot.py` | GPU | ~2 min | 2 zero-shot forecasts |
| 4 | `04_chronos_finetune.py --quick`, then without `--quick` | GPU | 10 min, then ~1–3 h total | 3 fine-tuned forecasts, step-selection log, 48-month model |
| 5 | `05_experiments.py` | GPU | ~5–10 min | battery table, merit-order table and figure |
| 6 | `06_report.py` | CPU | 1 min | results tables, DM p-values, figures |

Times are estimates; check them on your first run.

**Troubleshooting**
- *CUDA out of memory* during fine-tuning: add `--batch-size 48`.
- *Short on time*: `--max-steps 1000`, or run one size at a time (`--months 48` first: the merit-order test needs it).
- *"LoRA needs peft"*: run `pip install peft`. Without it, Chronos silently switches to full fine-tuning.
- *A day without 24 rows*: the data step stops on purpose; check daylight-saving handling before continuing.

## Design choices

Full reasoning and trade-offs are in the plan document. In short:

- **No look-ahead.** Covariates are day-ahead forecasts. The context for day D ends at D–1 23:00. Regime thresholds come from training data. The test year is never used to choose anything.
- **Same inputs for zero-shot and fine-tuned models** (85-day context, same covariates), so only the weights differ.
- **LoRA** (rank 8, learning rate 1e-5, 32 windows per batch). For each data size, the number of steps is chosen on 2016 by evaluating every 100 steps up to 2,000 and keeping the best; the model is then re-fitted on data up to 31 Dec 2016 with that many steps.
- **LEAR** is a compact re-implementation of the epftoolbox model (single 2-year calibration window, no ensemble), to avoid installing epftoolbox and TensorFlow.
- **Metrics:** MAE, rMAE (vs. naive), RMSE, CRPS (2 × average pinball loss over 9 quantiles), 80% interval coverage, one-sided multivariate Diebold–Mariano test.

## Limitations

- Data ends in 2017: older market regime, hourly rather than 15-minute products.
- The EPF datasets are part of fev-bench, which Chronos-2 is evaluated on; check the Chronos-2 paper for whether they were excluded from pretraining.
- One foundation model, one market, LoRA settings mostly at defaults, fine-tuned once.
- The battery rule is simplified (charging is not forced before discharging).

## Next steps

Recent data (2023–2025, 15-minute) · other foundation models (TimesFM, Moirai, TiRex, Toto, Chronos-3) · gas, CO₂ and cross-border covariates · multi-market fine-tuning and periodic refresh · tail calibration and ensembles.

## References

- Lago, Marcjasz, De Schutter, Weron (2021). Forecasting day-ahead electricity prices: a review of state-of-the-art algorithms, best practices and an open-access benchmark. Applied Energy. Data: https://zenodo.org/records/4624805
- Ansari et al. (2025). Chronos-2: From Univariate to Universal Forecasting. arXiv:2510.15821. Code: https://github.com/amazon-science/chronos-forecasting
- Uniejewski, Weron, Ziel (2018). Variance stabilizing transformations for electricity spot price forecasting. IEEE Trans. Power Systems.
