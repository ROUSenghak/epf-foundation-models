"""Project-wide settings: paths, date splits, quantiles.

Paths default to folders under the current working directory (run scripts from the repo root).
On Colab, set EPF_DATA and EPF_RESULTS to folders on Google Drive so results survive a disconnect.
"""

import os
from pathlib import Path

ROOT = Path(os.environ.get("EPF_ROOT", Path.cwd()))
DATA_DIR = Path(os.environ.get("EPF_DATA", ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("EPF_RESULTS", ROOT / "results"))
FORECAST_DIR = RESULTS_DIR / "forecasts"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
MODEL_DIR = RESULTS_DIR / "models"

MARKET = "DE"

# Time-based split (see the plan doc, "Evaluation design").
TRAIN_END = "2015-12-31"          # last day used to choose fine-tuning settings
VAL_START, VAL_END = "2016-01-01", "2016-12-31"
TEST_START, TEST_END = "2017-01-01", "2017-12-31"
FINAL_TRAIN_END = "2016-12-31"    # final fine-tuning uses data up to here

HOURS = 24
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
QCOLS = [f"q{q:.1f}" for q in QUANTILES]

# Chronos-2 settings shared by zero-shot and fine-tuning, so only the weights differ.
CHRONOS_MODEL_ID = "amazon/chronos-2"
CONTEXT_DAYS = 85                 # 85 * 24 = 2040 hours, about the model's default context
SEED = 42


def ensure_dirs() -> None:
    for d in (DATA_DIR, RESULTS_DIR, FORECAST_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
