import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "src"), str(HERE.parents[1] / "src")]


@pytest.fixture(scope="session")
def toy():
    """Synthetic market of 400 days, for tests only."""
    from epf.data import make_synthetic, to_market_data
    return to_market_data(make_synthetic("2015-01-05", "2016-02-08", seed=1), "DE_SYNTH")


@pytest.fixture(scope="session")
def real():
    from extreme.data import load_market
    from extreme.paths import PRICE_CSV
    if not PRICE_CSV.exists():
        pytest.skip("price data not on this machine")
    return load_market()
