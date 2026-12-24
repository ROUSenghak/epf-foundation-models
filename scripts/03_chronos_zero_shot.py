"""Step 3 (GPU): Chronos-2 zero-shot, with and without covariates.

    python scripts/03_chronos_zero_shot.py
    python scripts/03_chronos_zero_shot.py --context-ablation   # also 512 / 8192-hour contexts
"""

import argparse
import time

from epf import chronos_model, config, data, forecasts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--market", default="DE_RECENT")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--model", default=config.CHRONOS_MODEL_ID)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--context-ablation", action="store_true")
    args = parser.parse_args()
    config.use_market(args.market)

    md = data.load_market(args.market)
    pos = md.positions(args.start or config.TEST_START, args.end or config.TEST_END)
    pipe = chronos_model.load_pipeline(args.model)

    runs = [("chronos2_zs_univariate", False, config.CONTEXT_DAYS),
            ("chronos2_zs_covariates", True, config.CONTEXT_DAYS)]
    if args.context_ablation:
        runs += [("chronos2_zs_covariates_ctx21d", True, 21), ("chronos2_zs_covariates_ctx341d", True, 341)]

    for name, use_cov, ctx in runs:
        t = time.time()
        point, q = chronos_model.predict(pipe, md, pos, context_days=ctx, use_covariates=use_cov,
                                         batch_size=args.batch_size)
        print(f"{name}: {time.time() - t:.0f} s")
        forecasts.save(forecasts.make_frame(md, pos, point, name, q))


if __name__ == "__main__":
    main()
