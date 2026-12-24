"""Step 1 (CPU): download the data, run the checks, make the EDA plots.

    python scripts/01_prepare_data.py
"""

import argparse
import json

from epf import config, data, plots


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--market", default="DE_RECENT", help="DE_RECENT (default), DE, or DE_SYNTH for a smoke test")
    args = parser.parse_args()
    config.use_market(args.market)

    raw = data.download_market(args.market)
    checks = data.check_data(raw)
    data.save_checks(checks)
    print(json.dumps(checks, indent=2))

    data.to_market_data(raw, args.market)  # raises if any day does not have 24 rows
    plots.eda_plots(raw)
    print("Data OK. Next: scripts/02_baselines.py")


if __name__ == "__main__":
    main()
