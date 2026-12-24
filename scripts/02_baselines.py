"""Step 2 (CPU): naive and LEAR forecasts for the test year.

    python scripts/02_baselines.py                      # daily re-fit, the standard setup
    python scripts/02_baselines.py --recalibrate-every 7  # ~7x faster, for a first pass
"""

import argparse
import time

from epf import baselines, config, data, forecasts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--market", default="DE_RECENT")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--calibration-days", type=int, default=728)
    parser.add_argument("--recalibrate-every", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--skip-lear", action="store_true")
    args = parser.parse_args()
    config.use_market(args.market)
    start = args.start or config.TEST_START
    end = args.end or config.TEST_END

    md = data.load_market(args.market)
    pos = md.positions(start, end)
    print(f"{len(pos)} test days: {md.days[pos[0]].date()} -> {md.days[pos[-1]].date()}")

    forecasts.save(forecasts.make_frame(md, pos, baselines.naive_forecast(md, pos), "naive"))

    if not args.skip_lear:
        t = time.time()
        point = baselines.lear_forecast(md, pos, args.calibration_days, args.recalibrate_every, args.n_jobs)
        print(f"LEAR done in {(time.time() - t) / 60:.1f} min")
        forecasts.save(forecasts.make_frame(md, pos, point, "lear"))


if __name__ == "__main__":
    main()
