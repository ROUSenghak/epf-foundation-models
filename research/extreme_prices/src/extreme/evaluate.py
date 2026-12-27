"""Metrics for rare-event detection, probabilities and forecasts."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

EPS = 1e-6


def ap(y, s) -> float:
    """Average precision (step-wise sum of precision over recall increments, no interpolation)."""
    y = np.asarray(y)
    return float(average_precision_score(y, s)) if y.sum() else np.nan


def recall_at_budget(y, s, per_30_days: float, n_days: int) -> tuple[float, float]:
    """Highest recall whose number of false-alarm hours stays within the budget. Returns (recall, cut-off). Tied scores move together."""
    y, s = np.asarray(y, bool), np.asarray(s, float)
    if not y.any():
        return np.nan, np.inf
    allowed = per_30_days * n_days / 30
    order = np.argsort(-s, kind="stable")
    fp, tp, ss = np.cumsum(~y[order]), np.cumsum(y[order]), s[order]
    ok = np.flatnonzero((fp <= allowed) & np.r_[ss[1:] != ss[:-1], True])
    return (tp[ok[-1]] / y.sum(), ss[ok[-1]]) if len(ok) else (0.0, np.inf)


def confusion(y, alert) -> dict:
    y, a = np.asarray(y, bool), np.asarray(alert, bool)
    tp, fp, fn, tn = int((y & a).sum()), int((~y & a).sum()), int((y & ~a).sum()), int((~y & ~a).sum())
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    f = lambda b: (1 + b * b) * pr * rc / max(b * b * pr + rc, EPS)
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "precision": pr, "recall": rc, "F1": f(1), "F2": f(2),
            "balanced_acc": (rc + spec) / 2, "MCC": (tp * tn - fp * fn) / den if den else 0.0}


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p) - y) ** 2))


def log_loss(y, p) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - np.asarray(y)) * np.log(1 - p)))


def calibration_line(y, p) -> tuple[float, float]:
    """Slope and intercept of a logistic regression of the outcome on logit(p); (1, 0) is perfect."""
    from scipy.optimize import minimize
    y, z = np.asarray(y, float), np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))
    if y.sum() < 5:
        return np.nan, np.nan
    r = minimize(lambda b: np.mean(np.logaddexp(0, b[0] + b[1] * z) - y * (b[0] + b[1] * z)), [0.0, 1.0], method="BFGS")
    return float(r.x[1]), float(r.x[0])


def reliability(y, p, edges=(0, .002, .01, .03, .1, .2, .4, .6, .8, 1.0001)) -> pd.DataFrame:
    y, p = np.asarray(y, float), np.asarray(p, float)
    k = np.clip(np.digitize(p, edges) - 1, 0, len(edges) - 2)
    return pd.DataFrame({"bin": k, "p": p, "y": y}).groupby("bin").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"), events=("y", "sum"))


def ranking_scores(y, s, n_days: int, budget: float) -> dict:
    y = np.asarray(y)
    return {"events": int(y.sum()), "prevalence": float(y.mean()), "AP": ap(y, s),
            "ROC_AUC": float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan,
            "recall_at_budget": recall_at_budget(y, s, budget, n_days)[0]}


def probability_scores(y, p) -> dict:
    slope, icpt = calibration_line(y, p)
    ref = brier(y, np.full(len(y), np.mean(y)))
    return {"brier": brier(y, p), "brier_skill": 1 - brier(y, p) / ref if ref else np.nan, "log_loss": log_loss(y, p),
            "cal_slope": slope, "cal_intercept": icpt, "mean_p": float(np.mean(p))}


def interval_score(y, lo, hi, alpha=0.2):
    return (hi - lo) + 2 / alpha * np.maximum(lo - y, 0) + 2 / alpha * np.maximum(y - hi, 0)


def brier_parts(y, p) -> dict:
    """CORP decomposition (Dimitriadis et al., 2021): Brier = miscalibration - discrimination + uncertainty."""
    from sklearn.isotonic import IsotonicRegression
    y, p = np.asarray(y, float), np.asarray(p, float)
    c, u = brier(y, IsotonicRegression().fit(p, y).predict(p)), brier(y, np.full(len(y), y.mean()))
    return {"miscalibration": brier(y, p) - c, "discrimination": u - c, "uncertainty": u}
