"""One battery, one day at a time: the schedule is chosen from forecast prices and paid at the real ones."""
from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def schedule(price: np.ndarray, energy=2.0, power=1.0, efficiency=0.9, cycles=1.0, cost=5.0) -> np.ndarray:
    """Net sale per hour (MWh, + = sell). Starts and ends the day empty; never charges and discharges in the same hour.

    Half of the losses happen on charging and half on discharging. cost: wear and fees per MWh discharged.
    """
    H, e = len(price), np.sqrt(efficiency)
    # variables: charge c (grid side), discharge d (grid side), on/off b (1 = charging)
    obj = np.r_[price, -(price - cost), np.zeros(H)]
    L = np.tril(np.ones((H, H)))
    cons = [LinearConstraint(np.c_[e * L, -L / e, np.zeros((H, H))], 0, np.r_[np.full(H - 1, energy), 0]),       # state of charge
            LinearConstraint(np.c_[np.eye(H), np.zeros((H, H)), -power * np.eye(H)], -np.inf, 0),                 # charge only if b = 1
            LinearConstraint(np.c_[np.zeros((H, H)), np.eye(H), power * np.eye(H)], -np.inf, power),              # discharge only if b = 0
            LinearConstraint(np.r_[np.zeros(H), np.ones(H) / e, np.zeros(H)][None], 0, cycles * energy)]
    r = milp(obj, constraints=cons, bounds=Bounds(0, np.r_[np.full(2 * H, power), np.ones(H)]), integrality=np.r_[np.zeros(2 * H), np.ones(H)])
    if r.x is None:
        raise RuntimeError(r.message)
    return r.x[H:2 * H] - r.x[:H]


def profits(forecast: np.ndarray, real: np.ndarray, cost=5.0, **kw) -> np.ndarray:
    """Daily profit (EUR) of the schedules chosen from `forecast` (days, 24), paid at the real prices."""
    out = np.empty(len(real))
    for d in range(len(real)):
        s = schedule(forecast[d], cost=cost, **kw)
        out[d] = s @ real[d] - cost * np.clip(s, 0, None).sum()
    return out


def alert_value(y: np.ndarray, p: np.ndarray, ratios) -> np.ndarray:
    """Relative value of acting when p > r, for a user whose protection costs r times the avoided loss (Richardson, 2000).

    0 = as good as always or never acting, 1 = perfect knowledge.
    """
    y, s, out = np.asarray(y, bool), y.mean(), []
    for r in ratios:
        a = p > r
        expense = r * a.mean() + (y & ~a).mean()
        ref = min(r, s)
        out.append((ref - expense) / (ref - r * s))
    return np.array(out)
