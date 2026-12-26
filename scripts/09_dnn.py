"""DNN baseline after Lago et al. (2021): two hidden layers, 24 outputs (one per hour), average of 4 networks.

Same inputs as LEAR. Settings are chosen by random search on 2023 only, then frozen, so 2024 and 2025 stay
untouched. Simplifications against the paper: re-trained every 7 days instead of daily, random search of 48
settings, and no input selection.

    PYTHONPATH=src python scripts/09_dnn.py tune
    PYTHONPATH=src python scripts/09_dnn.py forecast 2024 2025
"""
import json
import sys
import time
from multiprocessing import get_context

import numpy as np
import torch
from torch import nn

from epf import config, data, forecasts
from epf.baselines import MedianAsinhScaler, lear_features

WINDOW = 1456          # days of history per training, the longest LEAR window
N_CONFIGS, N_MEMBERS, JOBS = 48, 4, 4
ACT = {"relu": nn.ReLU, "elu": nn.ELU, "softplus": nn.Softplus}

config.use_market("DE_RECENT")
MD = data.load_market()
OUT = config.FORECAST_DIR.parent / "second_year"
SETTINGS_FILE = config.FORECAST_DIR.parent / "tables" / "dnn_settings.json"


class StandardScaler:
    def fit(self, x):
        self.m, s = x.mean(0), x.std(0)
        self.s = np.where(s > 1e-9, s, 1.0)
        return self

    def transform(self, x):
        return (x - self.m) / self.s

    def inverse_transform(self, z):
        return z * self.s + self.m


SCALER = {"asinh": MedianAsinhScaler, "standard": StandardScaler}


def fit_predict(c, block, seed):
    """Train on the WINDOW days before block[0], return prices for the days in `block`, shape (n, 24)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    past = np.arange(max(7, block[0] - WINDOW), block[0])
    (x, d), (xb, db) = lear_features(MD, past), lear_features(MD, block)
    sx, sy = SCALER[c["x_scaler"]]().fit(x), SCALER[c["y_scaler"]]().fit(MD.price[past])
    x = torch.tensor(np.hstack([sx.transform(x), d]), dtype=torch.float32)
    xb = torch.tensor(np.hstack([sx.transform(xb), db]), dtype=torch.float32)
    y = torch.tensor(sy.transform(MD.price[past]), dtype=torch.float32)
    # early stopping on random whole weeks of the past window
    week = np.arange(len(past)) // 7
    held = np.isin(week, rng.choice(week.max() + 1, size=int(0.2 * (week.max() + 1)), replace=False))
    xt, yt, xv, yv = x[~held], y[~held], x[held], y[held]

    layers, n = [], x.shape[1]
    for width in (c["n1"], c["n2"]):
        layers += [nn.Linear(n, width)] + ([nn.BatchNorm1d(width)] if c["batchnorm"] else [])
        layers += [ACT[c["act"]](), nn.Dropout(c["dropout"])]
        n = width
    net = nn.Sequential(*layers, nn.Linear(n, 24))
    opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    best, state, wait = np.inf, None, 0
    for _ in range(500):
        net.train()
        for i in torch.randperm(len(xt)).split(64):
            if len(i) < 2:
                continue
            opt.zero_grad()
            (net(xt[i]) - yt[i]).abs().mean().backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = (net(xv) - yv).abs().mean().item()
        if v < best - 1e-5:
            best, state, wait = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= 20:
                break
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        return sy.inverse_transform(net(xb).numpy().astype(float))


def sample(rng):
    return {"n1": int(rng.choice([128, 256, 384, 512])), "n2": int(rng.choice([64, 128, 256])),
            "act": str(rng.choice(list(ACT))), "batchnorm": bool(rng.integers(2)),
            "dropout": round(float(rng.uniform(0, 0.4)), 2), "lr": float(10 ** rng.uniform(-3.5, -2.5)),
            "weight_decay": float(10 ** rng.uniform(-4, -0.5)),
            "x_scaler": str(rng.choice(list(SCALER))), "y_scaler": str(rng.choice(list(SCALER)))}


def _task(a):
    key, c, block, seed = a
    torch.set_num_threads(1)
    return key, block, fit_predict(c, block, seed)


def run(tasks):
    t0 = time.time()
    with get_context("spawn").Pool(JOBS) as pool:
        for i, r in enumerate(pool.imap_unordered(_task, tasks), 1):
            if i % 40 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} trainings, {(time.time() - t0) / 60:.1f} min", flush=True)
            yield r


def tune():
    rng = np.random.default_rng(config.SEED)
    configs = [sample(rng) for _ in range(N_CONFIGS)]
    months = [MD.positions(f"2023-{m:02d}-01", f"2023-{m + 2:02d}-28") for m in (1, 4, 7, 10)]
    err = {i: [] for i in range(N_CONFIGS)}
    for i, block, p in run([(i, c, b, 0) for i, c in enumerate(configs) for b in months]):
        err[i].append(np.abs(p - MD.price[block]).ravel())
    score = {i: float(np.concatenate(e).mean()) for i, e in err.items()}
    top = sorted(score, key=score.get)[:N_MEMBERS]
    SETTINGS_FILE.write_text(json.dumps([{**configs[i], "mae_2023": round(score[i], 3)} for i in top], indent=1))
    print("2023 errors, best to worst:", np.round(sorted(score.values()), 2))
    print(SETTINGS_FILE.read_text())


def forecast(years=(2024, 2025), weeks=None):
    members = json.loads(SETTINGS_FILE.read_text())
    for y in years:
        pos = MD.positions(f"{y}-01-01", f"{y}-12-31")
        blocks = [pos[i:i + 7] for i in range(0, len(pos), 7)][:weeks]
        pos = np.concatenate(blocks)
        pred = np.full((len(members), len(pos), 24), np.nan)
        tasks = [(m, c, b, 1000 * m + int(b[0])) for b in blocks for m, c in enumerate(members)]
        for m, b, p in run(tasks):
            pred[m, b - pos[0]] = p
        assert np.isfinite(pred).all()
        point = pred.mean(0)
        if y <= 2025:                               # the test year is scored once, by 13_test_year.py
            print(y, "MAE of each network", np.abs(pred - MD.price[pos]).mean((1, 2)).round(2),
                  "| average of 4:", round(np.abs(point - MD.price[pos]).mean(), 2), flush=True)
        if weeks is None:
            forecasts.make_frame(MD, pos, point, "dnn").to_parquet(OUT / f"dnn_{y}.parquet", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "tune":
        tune()
    else:
        forecast([int(y) for y in sys.argv[2:]] or (2024, 2025))
