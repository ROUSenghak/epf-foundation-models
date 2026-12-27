"""Everything the experiments share: data, events, base forecasts, feature tables and direct scores."""
from __future__ import annotations

import hashlib
from functools import lru_cache

import lightgbm
import numpy as np
import sklearn
import yaml

from . import events, features, models
from .data import load_forecast, load_market
from .paths import HERE, PRED

PROTOCOL = yaml.safe_load((HERE / "configs" / "protocol.yaml").read_text())
VAL, EVAL = PROTOCOL["periods"]["validation"], PROTOCOL["periods"]["evaluation"]
LONG, SHORT = PROTOCOL["periods"]["long_train_from"], PROTOCOL["periods"]["short_train_from"]
BUDGET = PROTOCOL["false_alarm_budget_per_30_days"]
JUST_BELOW = 0.005                       # prices move in steps of 0.01: P(price < 0) is P(price <= -0.005), so exact zeros do not count
ORDER = ["logit_l2", "logit_l1", "rf", "lgbm"]                        # simplest first
BASE = {("B", "short"): ["chronos", "tabpfn", "lear", "dnn"], ("B", "long"): ["chronos", "lear"],
        ("A", "long"): ["chronos_A", "lear_A"], ("A", "short"): ["chronos_A", "lear_A"], ("W", "long"): ["chronos_W"],
        ("B", "one"): ["chronos"], ("A", "one"): ["chronos_A"], ("W", "one"): ["chronos_W"]}      # one model, three information sets


@lru_cache(None)
def market():
    return load_market()


@lru_cache(None)
def forecast(name: str):
    """(point, quantiles). 'mix' is the 50/50 average of the original study, 'mix_A' averages the two strict models."""
    if name == "mix":
        (a, qa), (b, qb) = forecast("chronos"), forecast("tabpfn")
        return (a + b) / 2, (qa + qb) / 2
    if name == "mix_A":
        return (forecast("chronos_A")[0] + forecast("lear_A")[0]) / 2, None
    if name == "chronos_W":                   # weather-based from May 2024; earlier days are only ever used for training
        (a, qa), (b, qb) = load_forecast("chronos", market()), load_forecast("chronos_W", market())
        new = np.isfinite(b[:, :1])
        return np.where(new, b, a), np.where(new[..., None], qb, qa)
    return load_forecast(name, market())


@lru_cache(None)
def event(name: str, window: int = 90, q: float = 0.99):
    """(label (days, 24), threshold per day, scale used for the features)."""
    P = market().price
    if name == "high":
        u = events.rolling_threshold(P, window, q)
        return events.label_high(P, u), u, "relative"
    if name == "neg":
        return events.label_low(P, 0.0), np.zeros(len(P)), "fixed"
    if name.startswith("high"):
        level = float(name[4:])
        return events.label_high(P, level), np.full(len(P), level), "fixed"
    raise ValueError(name)


@lru_cache(None)
def tails(setting: str) -> np.ndarray:
    """The 21 native quantiles of Chronos-2 (scripts/16_chronos_tails.py), or None if they were not computed for this setting."""
    path = PRED / f"chronos_tails_{setting}.npy"
    return np.load(path).astype(float) if path.exists() else None


@lru_cache(8)
def table(name: str, setting: str = "B", span: str = "short", window: int = 90, q: float = 0.99):
    y, u, scale = event(name, window, q)
    extra = {f"chronos{'' if setting == 'B' else '_' + setting}": tails(setting)}
    proxy = weather_renewables() if setting == "W" else None
    return features.build(market(), u, y, {m: forecast(m) for m in BASE[setting, span]}, setting, scale, proxy, extra)


@lru_cache(None)
def weather_renewables() -> np.ndarray:
    """Wind + solar for setting W: predicted from archived weather from May 2024, the published forecast before (training days only)."""
    p = np.load(PRED / "res_proxy.npy")
    return np.where(np.isfinite(p), p, market().covariates["res_fc"])


def direct_scores(name: str, setting: str = "B", window: int = 90, q: float = 0.99) -> dict[str, np.ndarray]:
    """Scores that need no training: price forecast minus threshold, and the place of the threshold in the forecast range."""
    _, u, _ = event(name, window, q)
    sign = -1 if name == "neg" else 1
    models = {"B": ["naive", "lear", "dnn", "chronos", "tabpfn", "mix"], "A": ["naive", "lear_A", "chronos_A", "mix_A"], "W": ["naive", "chronos_W"]}[setting]
    out = {}
    for m in models:
        p, qs = forecast(m)
        out[f"{m}: point"] = sign * (p - u[:, None])
        if name == "high":                      # the same rescaling the classifiers get
            out[f"{m}: scaled"] = (p - u[:, None]) / features.relative_scale(market().price, u)[1][:, None]
        if qs is not None:
            out[f"{m}: range"] = sign * features.exceed_score(qs, u)
    p = features.exceed_probability(tails(setting), u - JUST_BELOW * (name == "neg"))
    out[f"chronos{'' if setting == 'B' else '_' + setting}: probability"] = 1 - p if name == "neg" else p
    return out


def positions(period) -> np.ndarray:
    return market().positions(*period)


def detector(name: str, setting: str = "B", span: str = "short", kind: str = "lgbm", groups: str = "ABCDE", first: str | None = None,
             last: str | None = None, window: int = 90, q: float = 0.99, columns=None, train_from: str | None = None, **kw) -> np.ndarray:
    """Walk-forward event probabilities, (days, 24). Stored on disk under a key made of the inputs, labels and settings,
    so the same fit is never repeated and a changed input can never return an old result."""
    t, y = table(name, setting, span, window, q), event(name, window, q)[0]
    x = t.x[columns or t.cols(groups)]
    first, last = first or VAL[0], last or VAL[1]
    train_from = train_from or (SHORT if span == "short" else LONG)
    stop = 24 * (market().pos(last) + 1)
    h = hashlib.sha256(x.to_numpy()[:stop].tobytes() + y[:stop // 24].tobytes())
    h.update(repr((list(x.columns), first, last, train_from, sorted(kw.items()), models.make(kind, **{k: v for k, v in kw.items() if k not in ("window_days", "min_events")}).get_params(),
                   sklearn.__version__, lightgbm.__version__)).encode())
    path = PRED / "detectors" / f"{name}_{setting}_{span}_{kind}_{h.hexdigest()[:12]}.npy"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, models.walk_forward(x, y, market().days, first, last, train_from, kind, **kw).astype(np.float32))
    return np.load(path).astype(float)


def selected() -> dict:
    """Choices frozen on the validation period, before 2026 was scored: configs/selected.yaml."""
    return yaml.safe_load((HERE / "configs" / "selected.yaml").read_text())


def best_detector(name: str, setting: str = "B", first: str | None = None, last: str | None = None, **over) -> np.ndarray:
    c = {**selected()["classifier"][name][setting], **over}
    return detector(name, setting, c["span"], c["kind"], first=first, last=last, **c.get("params", {}))
