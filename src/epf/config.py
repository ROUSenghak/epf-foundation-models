"""Project-wide settings: paths, date splits, quantiles.

Paths default to data/ and results/ under the repo root, wherever the code is run from.
On Colab, set EPF_DATA and EPF_RESULTS to folders on Google Drive so results survive a disconnect.
"""

import os
from pathlib import Path

def _default_root() -> Path:
    # the repo root (src/epf/config.py -> ../..), so notebooks/ and scripts share data/ and results/;
    # fall back to cwd for a non-editable install
    repo = Path(__file__).resolve().parents[2]
    return repo if (repo / "pyproject.toml").exists() else Path.cwd()


ROOT = Path(os.environ.get("EPF_ROOT", _default_root()))
DATA_DIR = Path(os.environ.get("EPF_DATA", ROOT / "data"))
_RESULTS_BASE = Path(os.environ.get("EPF_RESULTS", ROOT / "results"))
RESULTS_DIR = _RESULTS_BASE
FORECAST_DIR = RESULTS_DIR / "forecasts"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
MODEL_DIR = RESULTS_DIR / "models"

MARKET = "DE"

SPLITS = {
    "DE": {
        "TRAIN_END": "2015-12-31",
        "VAL_START": "2016-01-01",
        "VAL_END": "2016-12-31",
        "TEST_START": "2017-01-01",
        "TEST_END": "2017-12-31",
    },
    "DE_RECENT": {
        "TRAIN_END": "2023-12-31",
        "VAL_START": "2024-01-01",
        "VAL_END": "2024-12-31",
        "TEST_START": "2025-01-01",
        "TEST_END": "2025-12-31",
    },
    "DE_SYNTH": {
        "TRAIN_END": "2015-12-31",
        "VAL_START": "2016-01-01",
        "VAL_END": "2016-12-31",
        "TEST_START": "2017-01-01",
        "TEST_END": "2017-12-31",
    },
}

# Time-based split — defaults for DE, call use_market() to switch.
TRAIN_END = "2015-12-31"
VAL_START, VAL_END = "2016-01-01", "2016-12-31"
TEST_START, TEST_END = "2017-01-01", "2017-12-31"
FINAL_TRAIN_END = "2016-12-31"

HOURS = 24
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
QCOLS = [f"q{q:.1f}" for q in QUANTILES]

CHRONOS_MODEL_ID = "amazon/chronos-2"
CONTEXT_DAYS = 85                 # 85 * 24 = 2040 hours, about the model's default context
SEED = 42


def use_market(name: str) -> None:
    """Switch all date-split globals and results directories to the named market."""
    global MARKET, TRAIN_END, VAL_START, VAL_END, TEST_START, TEST_END, FINAL_TRAIN_END
    global RESULTS_DIR, FORECAST_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR
    s = SPLITS[name]
    MARKET = name
    TRAIN_END = s["TRAIN_END"]
    VAL_START = s["VAL_START"]
    VAL_END = s["VAL_END"]
    TEST_START = s["TEST_START"]
    TEST_END = s["TEST_END"]
    FINAL_TRAIN_END = s["VAL_END"]
    RESULTS_DIR = _RESULTS_BASE / name
    FORECAST_DIR = RESULTS_DIR / "forecasts"
    FIG_DIR = RESULTS_DIR / "figures"
    TABLE_DIR = RESULTS_DIR / "tables"
    MODEL_DIR = RESULTS_DIR / "models"


def ensure_dirs() -> None:
    for d in (DATA_DIR, RESULTS_DIR, FORECAST_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
