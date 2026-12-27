"""Paths and constants. Nothing here writes to the original data/ or results/ folders."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]            # research/extreme_prices
REPO = HERE.parents[1]
RESULTS = HERE / "results"
PRED, METRICS, FIGS, TABLES = (RESULTS / x for x in ("predictions", "metrics", "figures", "tables"))
OLD = REPO / "results" / "DE_RECENT"                  # forecasts of the original study, read only
PRICE_CSV = REPO / "data" / "test_2026" / "DE_RECENT.csv"
SEED = 42
