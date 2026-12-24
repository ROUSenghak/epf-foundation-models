"""Step 5: signature experiments.

  Battery value (CPU, uses saved forecasts).
  Merit-order response test (GPU): zero-shot vs. the 48-month fine-tuned model.

    python scripts/05_experiments.py
    python scripts/05_experiments.py --skip-merit-order   # battery only, no GPU needed
"""

import argparse

import pandas as pd

from epf import chronos_model, config, data, experiments, forecasts, plots


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--market", default="DE_RECENT")
    parser.add_argument("--skip-merit-order", action="store_true")
    parser.add_argument("--every-nth-day", type=int, default=1, help="Subsample test days to run faster")
    parser.add_argument("--model", default=config.CHRONOS_MODEL_ID)
    parser.add_argument("--finetuned", default=str(config.MODEL_DIR / "chronos2_ft_48m_final" / "finetuned-ckpt"))
    args = parser.parse_args()
    config.use_market(args.market)
    config.ensure_dirs()

    # Battery value
    fc = forecasts.load_all()
    fc = fc[~fc["model"].str.endswith("_quick")]
    battery = experiments.battery_backtest(fc)
    battery.to_csv(config.TABLE_DIR / "battery.csv", index=False)
    print(battery.to_string(index=False))

    if args.skip_merit_order:
        return

    # Merit-order response
    md = data.load_market(args.market)
    pos = md.positions(config.TEST_START, config.TEST_END)[:: args.every_nth_day]
    factors = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3)
    models = {"chronos2_zs_covariates": args.model, "chronos2_ft_48m": args.finetuned}
    responses = []
    for name, path in models.items():
        try:
            pipe = chronos_model.load_pipeline(path)
        except Exception as e:  # e.g. fine-tuned model not saved yet
            print(f"Skipping {name}: {e}")
            continue

        def predict_fn(scale, pipe=pipe):
            return chronos_model.predict(pipe, md, pos, future_scale=scale)[0]

        r = experiments.merit_order_response(predict_fn, md, pos, factors)
        r["model"] = name
        responses.append(r)
    responses = pd.concat(responses, ignore_index=True)
    responses.to_csv(config.TABLE_DIR / "merit_order_responses.csv", index=False)

    ref = experiments.empirical_reference(md, md.positions(config.VAL_START, config.VAL_END), factors)
    ref.to_csv(config.TABLE_DIR / "merit_order_reference.csv", index=False)
    print(f"Market slope (OLS on 2016): {ref['slope_eur_per_gw'].iloc[0]:.2f} EUR/MWh per GW of wind + solar")
    summary = responses.groupby(["model", "load_level", "factor"])["delta"].mean().unstack("factor").round(2)
    print(summary.to_string())
    summary.to_csv(config.TABLE_DIR / "merit_order_summary.csv")
    plots.merit_order_plot(responses, ref)


if __name__ == "__main__":
    main()
