"""Step 4 (GPU): LoRA fine-tuning of Chronos-2 at several data sizes (the few-shot learning curve).

For each size (3, 12, 48 months):
  1. Selection: fine-tune on the N months ending 31 Dec 2015, evaluating on 2016 days every 100 steps.
     The step with the lowest validation loss is kept.
  2. Final: fine-tune again with that many steps on the N months ending 31 Dec 2016, then forecast 2017.
The test year is never used to choose anything.

    python scripts/04_chronos_finetune.py --quick     # 10-minute smoke test first
    python scripts/04_chronos_finetune.py             # full run
"""

import argparse
import json
import shutil
import time

from epf import chronos_model, config, data, forecasts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--market", default="DE_RECENT")
    parser.add_argument("--model", default=config.CHRONOS_MODEL_ID)
    parser.add_argument("--months", type=int, nargs="+", default=[3, 12, 48])
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--mode", choices=["lora", "full"], default="lora")
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--val-every-nth-day", type=int, default=7)
    parser.add_argument("--keep-models", type=int, nargs="*", default=[48],
                        help="Sizes whose final model is kept on disk (the merit-order test needs 48)")
    parser.add_argument("--quick", action="store_true", help="Tiny run to check everything works")
    args = parser.parse_args()
    config.use_market(args.market)

    test_start, test_end = config.TEST_START, config.TEST_END
    suffix = ""
    if args.quick:
        args.months, args.max_steps, args.eval_every, args.val_every_nth_day = [3], 200, 50, 28
        test_end, suffix = f"{test_start[:4]}-01-28", "_quick"   # first 4 weeks of the test year
        print("QUICK MODE: results are only a smoke test")

    md = data.load_market(args.market)
    base = chronos_model.load_pipeline(args.model)
    val_pos = md.positions(config.VAL_START, config.VAL_END)[:: args.val_every_nth_day]
    test_pos = md.positions(test_start, test_end)
    log = {}

    for months in args.months:
        n_days = round(months * 30.44)
        name = f"chronos2_ft_{months}m{suffix}"
        t = time.time()

        # 1. choose the number of steps on 2016
        sel_dir = config.MODEL_DIR / f"{name}_select"
        train = chronos_model.training_inputs(md, md.pos(config.VAL_START), n_days)
        val = chronos_model.validation_inputs(md, val_pos)
        _, history = chronos_model.finetune(base, train, args.max_steps, str(sel_dir), val_inputs=val,
                                            learning_rate=args.lr, mode=args.mode, batch_size=args.batch_size,
                                            eval_every=args.eval_every)
        best_step = min(history, key=lambda h: h[1])[0] if history else args.max_steps
        shutil.rmtree(sel_dir, ignore_errors=True)
        print(f"{name}: best step {best_step} (val loss by step: {history})")

        # 2. re-fit on data up to 31 Dec 2016 and forecast 2017
        final_dir = config.MODEL_DIR / f"{name}_final"
        train = chronos_model.training_inputs(md, md.pos(test_start), n_days)
        ft_pipe, _ = chronos_model.finetune(base, train, best_step, str(final_dir), learning_rate=args.lr,
                                            mode=args.mode, batch_size=args.batch_size)
        point, q = chronos_model.predict(ft_pipe, md, test_pos)
        forecasts.save(forecasts.make_frame(md, test_pos, point, name, q))
        if months not in args.keep_models or args.quick:
            shutil.rmtree(final_dir, ignore_errors=True)

        log[name] = {"months": months, "train_days": n_days, "best_step": best_step, "val_history": history,
                     "lr": args.lr, "mode": args.mode, "batch_size": args.batch_size,
                     "minutes": round((time.time() - t) / 60, 1)}
        config.ensure_dirs()
        with open(config.TABLE_DIR / f"finetune_log{suffix}.json", "w") as f:
            json.dump(log, f, indent=2)
        del ft_pipe


if __name__ == "__main__":
    main()
