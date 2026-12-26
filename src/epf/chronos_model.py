"""Chronos-2: zero-shot inference and LoRA fine-tuning, written for chronos-forecasting 3.x.

Inputs follow the library's list-of-dicts format:
    {"target": history,                      # prices up to D-1 23:00
     "past_covariates": {name: history},      # covariate values over the same history
     "future_covariates": {name: day_D}}      # the day-ahead forecasts for day D (wind + solar: published ~18:00 on D-1)
"""

from __future__ import annotations

import numpy as np

from . import config
from .data import MarketData


def load_pipeline(model_id_or_path: str = config.CHRONOS_MODEL_ID, device: str | None = None):
    import torch
    from chronos import Chronos2Pipeline

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        print("WARNING: no GPU found, Chronos-2 will run on CPU (slow for fine-tuning).")
    return Chronos2Pipeline.from_pretrained(model_id_or_path, device_map=device)


def build_inputs(
    data: MarketData,
    positions: np.ndarray,
    context_days: int = config.CONTEXT_DAYS,
    use_covariates: bool = True,
    future_scale: dict[str, float] | None = None,
) -> list[dict]:
    """One input dict per target day. The context ends at D-1 23:00.

    future_scale multiplies the day-D forecast of a covariate (e.g. {"res_fc": 1.2} = 20% more wind and
    solar than forecast). Used only by the merit-order experiment; the history is left unchanged.
    """
    future_scale = future_scale or {}
    inputs = []
    for t in positions:
        start = max(0, t - context_days)
        item = {"target": data.price[start:t].ravel().astype(np.float32)}
        if use_covariates:
            item["past_covariates"] = {
                k: m[start:t].ravel().astype(np.float32) for k, m in data.covariates.items()
            }
            item["future_covariates"] = {
                k: (m[t] * future_scale.get(k, 1.0)).astype(np.float32) for k, m in data.covariates.items()
            }
        inputs.append(item)
    return inputs


def predict(
    pipeline,
    data: MarketData,
    positions: np.ndarray,
    context_days: int = config.CONTEXT_DAYS,
    use_covariates: bool = True,
    future_scale: dict[str, float] | None = None,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Forecast the 24 hours of each day at `positions`. Returns (median (n, 24), quantiles (n, 24, Q))."""
    inputs = build_inputs(data, positions, context_days, use_covariates, future_scale)
    quantiles, median = pipeline.predict_quantiles(
        inputs,
        prediction_length=config.HOURS,
        quantile_levels=config.QUANTILES,
        batch_size=batch_size,
    )
    q = np.stack([x[0].float().cpu().numpy() for x in quantiles])   # each x: (1, 24, Q)
    m = np.stack([x[0].float().cpu().numpy() for x in median])      # each x: (1, 24)
    return m, q


def training_inputs(data: MarketData, end_pos: int, n_days: int):
    """One long series of the n_days ending just before end_pos, for fine-tuning.

    Training windows are sampled at random inside it by the library. Covariates are marked as
    known-future, so the model learns to use the day-ahead forecasts for the horizon.
    """
    from chronos.chronos2.preprocess import from_list_of_dicts

    start = max(0, end_pos - n_days)
    item = {
        "target": data.price[start:end_pos].ravel().astype(np.float32),
        "past_covariates": {k: m[start:end_pos].ravel().astype(np.float32) for k, m in data.covariates.items()},
    }
    return from_list_of_dicts([item], prediction_length=config.HOURS, known_covariates_names=data.covariate_names)


def validation_inputs(data: MarketData, positions: np.ndarray, context_days: int = config.CONTEXT_DAYS):
    """One series per validation day: context + the day itself. The library scores the last 24 hours."""
    from chronos.chronos2.preprocess import from_list_of_dicts

    items = []
    for t in positions:
        start = max(0, t - context_days)
        items.append(
            {
                "target": data.price[start : t + 1].ravel().astype(np.float32),
                "past_covariates": {
                    k: m[start : t + 1].ravel().astype(np.float32) for k, m in data.covariates.items()
                },
            }
        )
    return from_list_of_dicts(items, prediction_length=config.HOURS, known_covariates_names=data.covariate_names)


def _loss_recorder():
    """A Trainer callback that keeps (step, eval_loss) pairs, to pick the best number of steps."""
    from transformers import TrainerCallback

    class EvalLossRecorder(TrainerCallback):
        def __init__(self):
            self.history: list[tuple[int, float]] = []

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if metrics and "eval_loss" in metrics:
                self.history.append((int(state.global_step), float(metrics["eval_loss"])))

    return EvalLossRecorder()


def finetune(
    pipeline,
    train_inputs,
    num_steps: int,
    output_dir: str,
    val_inputs=None,
    learning_rate: float = 1e-5,
    mode: str = "lora",
    batch_size: int = 96,
    context_days: int = config.CONTEXT_DAYS,
    eval_every: int = 100,
    seed: int = config.SEED,
):
    """Fine-tune a copy of `pipeline`. Returns (new_pipeline, eval_history).

    With val_inputs, the library evaluates every `eval_every` steps and reloads the best checkpoint at
    the end, so the returned model is the best one seen; eval_history says which step that was.
    batch_size counts series including covariates (3 per item for DE), so 96 = 32 training windows.
    """
    import transformers

    if mode == "lora":
        try:
            import peft  # noqa: F401
        except ImportError as e:
            raise ImportError("LoRA needs `pip install peft`; without it Chronos falls back to full fine-tuning.") from e

    transformers.set_seed(seed)
    recorder = _loss_recorder()
    extra = {"seed": seed}
    if val_inputs is not None:
        extra.update(eval_steps=eval_every, save_steps=eval_every)
    new_pipeline = pipeline.fit(
        inputs=train_inputs,
        prediction_length=config.HOURS,
        validation_inputs=val_inputs,
        finetune_mode=mode,
        context_length=context_days * config.HOURS,
        learning_rate=learning_rate,
        num_steps=num_steps,
        batch_size=batch_size,
        min_past=7 * config.HOURS,
        output_dir=output_dir,
        callbacks=[recorder],
        **extra,
    )
    return new_pipeline, recorder.history
