"""Landscape infographic of the study: icons, a diagram of the method and three plots. The 2026 numbers are read from the final test.

    PYTHONPATH=src python scripts/19_infographic.py   # writes results/DE_RECENT/figures/story/28_infographic.png and .pdf

Needs Google Chrome to turn the drawing into PNG and PDF (set CHROME if it is installed elsewhere).
Every result is computed from the forecasts, and the asserts stop the script if a sentence is no longer true.
"""
import importlib.util
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from epf import forecasts

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("stage", HERE / "15_stage_plots.py")
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)
MD = stage.MD
ICONS = json.loads((HERE / "poster_icons.json").read_text())
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

W, H = 1920, 1080
INK, MUTED, LINE, PAGE = "#16213a", "#5a6377", "#dfe4ec", "#f3f5f9"
BLUE, TEAL, PURPLE, ORANGE, BROWN, GRAY, SUN = "#257de0", "#00a383", "#7b4fd0", "#f47230", "#8a6d3b", "#a0a7b4", "#f2a900"
EXAMPLE = "2025-05-20"                                      # a day of the "typical week" in 7_typical_week.png
svg = []
add = svg.append


def text(x, y, s, size=20, color=INK, bold=False, anchor="start"):
    add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{s}</text>')


def icon(name, cx, cy, size, color, width=2):
    k = size / 24
    add(f'<g transform="translate({cx - size / 2} {cy - size / 2}) scale({k})" fill="none" stroke="{color}" stroke-width="{width}" '
        f'stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</g>')


def badge(name, cx, cy, r, color):
    """White icon on a coloured circle."""
    add(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{color}"/>')
    icon(name, cx, cy, r * 1.15, "white")


def card(x, y, w, h, stroke=LINE, sw=1.5):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="white" stroke="{stroke}" stroke-width="{sw}"/>')


def step(x, y, n, s):
    add(f'<circle cx="{x + 15}" cy="{y - 8}" r="15" fill="{INK}"/>')
    text(x + 15, y - 1.5, n, 18, "white", True, "middle")
    text(x + 41, y, s, 22, INK, True)


def arrow(points):
    add(f'<path d="{points}" fill="none" stroke="{INK}" stroke-width="3.5" stroke-linecap="round" marker-end="url(#head)"/>')


def line(xs, ys, color, width=3, extra=""):
    add(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs, ys))}" fill="none" stroke="{color}" stroke-width="{width}" '
        f'stroke-linejoin="round" stroke-linecap="round" {extra}/>')


def spark(x, y, w, h, v, color):
    v = np.asarray(v, float)
    ys = y + h - h * (v - v.min()) / (v.max() - v.min())
    line(np.linspace(x, x + w, len(v)), ys, color, 2.6)


def scale(v, lo, hi, top, bottom):
    return bottom - (np.asarray(v, float) - lo) / (hi - lo) * (bottom - top)


def flow(P, T):
    """The diagram: inputs, two models, average, forecast."""
    y, h = 160, 320
    i = int(MD.positions(EXAMPLE, EXAMPLE)[0])
    j = i - int(MD.positions("2025-01-01", "2025-12-31")[0])
    cov = MD.covariates
    # 1 inputs
    card(56, y, 500, h)
    step(80, y + 42, 1, "What goes in")
    rows = [("chart-line", INK, "Past prices", "until today", MD.price[i - 3:i].ravel()),
            ("plug-zap", ORANGE, "Demand forecast", "for tomorrow", cov["load_fc"][i]),
            ("wind", SUN, "Wind + solar forecast", "for tomorrow", cov["res_fc"][i])]
    for k, (ic, c, name, sub, v) in enumerate(rows):
        cy = y + 102 + 80 * k
        badge(ic, 108, cy, 28, c)
        text(152, cy - 3, name, 21, INK, True)
        text(152, cy + 21, sub, 18, MUTED)
        spark(398, cy - 22, 134, 44, v, c)
    # 2 models
    x = 640
    for k, (ic, c, name, a, b) in enumerate((("activity", BLUE, "Chronos-2", "Reads the last 85 days", "as one long time series"),
                                             ("table-2", TEAL, "TabPFN-2", "Reads the last 4 years", "as rows in a table"))):
        cy = y + 109 + 138 * k
        card(x, cy - 57, 400, 116, c, 2.5)
        badge(ic, x + 58, cy + 1, 35, c)
        text(x + 112, cy - 17, name, 24, INK, True)
        text(x + 112, cy + 12, a, 19, MUTED)
        text(x + 112, cy + 37, b, 19, MUTED)
        arrow(f"M 566 {y + 160} C 600 {y + 160}, 590 {cy}, 626 {cy}")
        arrow(f"M {x + 410} {cy} C {x + 446} {cy}, {x + 446} {y + 178}, {x + 476} {y + 178}")
    step(x, y + 32, 2, "Two ready-made AI models")
    # 3 average
    badge("merge", 1186, y + 178, 56, PURPLE)
    step(1112, y + 82, 3, "Average")
    text(1186, y + 268, "simple 50 / 50", 19, MUTED, anchor="middle")
    arrow(f"M 1252 {y + 178} L 1290 {y + 178}")
    # 4 forecast
    real, pred = T[2025][j], P["mix", 2025][j]
    x0, w = 1304, 560
    card(x0, y, w, h)
    step(x0 + 24, y + 42, 4, "Tomorrow’s 24 hourly prices")
    left, right, top, bottom = x0 + 74, x0 + w - 30, y + 116, y + 272
    lo, hi = 0, 200
    for v in (0, 100, 200):
        gy = scale(v, lo, hi, top, bottom)
        add(f'<line x1="{left}" x2="{right}" y1="{gy}" y2="{gy}" stroke="{LINE}" stroke-width="1.5"/>')
        text(left - 10, gy + 6, f"€{v}", 17, MUTED, anchor="end")
    xs = np.linspace(left, right, 24)
    line(xs, scale(real, lo, hi, top, bottom), INK, 3)
    line(xs, scale(pred, lo, hi, top, bottom), PURPLE, 4)
    icon("sun", xs[13], bottom - 48, 38, SUN, 2.2)
    icon("moon", xs[17] - 6, top + 16, 28, INK)
    for hr in (0, 6, 12, 18):
        text(xs[hr], bottom + 27, f"{hr:02d}:00", 17, MUTED, anchor="middle")
    ly = y + 78
    for lx, c, s in ((x0 + 26, PURPLE, "Forecast"), (x0 + 158, INK, "Real price")):
        add(f'<line x1="{lx}" x2="{lx + 28}" y1="{ly - 6}" y2="{ly - 6}" stroke="{c}" stroke-width="4" stroke-linecap="round"/>')
        text(lx + 38, ly, s, 18)
    text(x0 + w - 28, ly, "Example: 20 May 2025", 17, MUTED, anchor="end")
    print("example day error", np.abs(real - pred).mean().round(1))


def headline(x, y, ic, c, big, a, b):
    badge(ic, x + 58, y + 60, 34, c)
    text(x + 108, y + 80, big, 54, INK, True)
    text(x + 28, y + 128, a, 23, INK, True)
    text(x + 28, y + 155, b, 18, MUTED)


def bars(x, y, w, rows, label, top, stepy, value_pad=10):
    """Bars from zero with an icon in front of each label."""
    x0 = x + label
    for k, (ic, c, name, v, bold) in enumerate(rows):
        cy = y + k * stepy
        icon(ic, x + 40, cy, 23, c, 2.3)
        text(x + 62, cy + 7, name, 19, INK, bold)
        add(f'<rect x="{x0}" y="{cy - 12}" width="{(w - label) * v / top:.1f}" height="24" rx="4" fill="{c}"/>')


def main():
    P, T = stage.all_points()
    err = {k: np.abs(p - T[k[1]]).mean() for k, p in P.items()}
    fc = forecasts.load_all()
    m = {n: np.abs(stage.points(fc[fc.model == f"chronos2_{n}"]) - T[2025]).mean()
         for n in ("zs_univariate", "zs_covariates", "ft_3m", "ft_12m", "ft_48m")}
    cut = 100 * (1 - m["zs_covariates"] / m["zs_univariate"])
    gain = {y: 100 * (1 - err["mix", y] / err["lear", y]) for y in stage.YEARS}
    # daily errors of the fine-tuned models against no fine-tuning: only 3 months is clearly different, and it is worse
    day = {n: np.abs(stage.points(fc[fc.model == f"chronos2_{n}"]) - T[2025]).mean(1) for n in m}
    z = {n: (d := day[n] - day["zs_covariates"]).mean() / (d.std(ddof=1) / np.sqrt(len(d))) for n in ("ft_3m", "ft_12m", "ft_48m")}
    print("fine-tuning z-scores (positive = worse)", {k: round(float(v), 2) for k, v in z.items()})
    assert z["ft_3m"] > 1.645 and abs(z["ft_12m"]) < 1.645 and abs(z["ft_48m"]) < 1.645
    assert all(err[a, y] < err["lear", y] for a in ("chronos2", "tabpfn2") for y in stage.YEARS)
    # the final test on 2026 was scored once by 13_test_year.py: only read its files here
    final = pd.read_csv(stage.RESULTS / "final_test_2026" / "scores.csv", index_col=0)["MAE"]
    won = pd.read_csv(stage.RESULTS / "final_test_2026" / "comparisons.csv", index_col=0)
    assert (won.loc[["mix beats lear", "tabpfn2 beats lear", "chronos2 beats lear"], "result"] == "yes").all()

    add(f'<rect width="{W}" height="{H}" fill="{PAGE}"/>')
    add(f'<defs><marker id="head" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="4.6" markerHeight="4.6" orient="auto">'
        f'<path d="M0 0 L10 5 L0 10 z" fill="{INK}"/></marker></defs>')
    add(f'<rect x="56" y="36" width="88" height="88" rx="20" fill="{INK}"/>')
    icon("zap", 100, 80, 52, "#ffd24a")
    text(168, 78, "Can ready-made AI models predict electricity prices?", 48, INK, True)
    text(168, 117, "Yes: in Germany they beat the standard model, also in the final test on 2026. Fine-tuning one of them, Chronos-2, brought no clear gain.", 25, MUTED)
    flow(P, T)

    y, h, w, g = 504, 462, 586, 25
    X = [56 + k * (w + g) for k in range(3)]
    for x in X:
        card(x, y, w, h)
    # A: what the forecasts bring, in three kinds of hours
    headline(X[0], y, "cloud-sun", SUN, f"−{cut:.0f}% error", "Demand, wind and solar forecasts helped", "Average error of Chronos-2 in 2025, € per MWh")
    res = MD.covariates["res_fc"]
    windy = res[MD.positions("2025-01-01", "2025-12-31")] > np.quantile(res[MD.positions("2024-01-01", "2024-12-31")], 0.8)
    miss = {n: np.abs(stage.points(fc[fc.model == f"chronos2_{n}"]) - T[2025]) for n in ("zs_univariate", "zs_covariates")}
    for lx, c, s in ((28, GRAY, "Past prices only"), (212, BLUE, "+ the forecasts")):
        add(f'<rect x="{X[0] + lx}" y="{y + 180}" width="18" height="18" rx="4" fill="{c}"/>')
        text(X[0] + lx + 27, y + 195, s, 18)
    for k, (ic, name, sub, keep) in enumerate((("calendar-days", "All hours", "of 2025", np.full(windy.shape, True)),
                                               ("wind", "Windy or sunny", "top 20% of hours*", windy),
                                               ("trending-down", "Negative prices", "below €0", T[2025] < 0))):
        cy = y + 243 + 74 * k
        icon(ic, X[0] + 42, cy, 28, INK)
        text(X[0] + 72, cy - 3, name, 19, INK, True)
        text(X[0] + 72, cy + 19, sub, 17, MUTED)
        for dy, n, c in ((-14, "zs_univariate", GRAY), (14, "zs_covariates", BLUE)):
            v = miss[n][keep].mean()
            bw = (w - 236 - 80) * v / 24
            add(f'<rect x="{X[0] + 236}" y="{cy + dy - 12}" width="{bw:.1f}" height="24" rx="4" fill="{c}"/>')
            text(X[0] + 236 + bw + 10, cy + dy + 7, f"{v:.1f}", 20, INK, n == "zs_covariates")
    text(X[0] + 28, y + 446, "*by the wind and solar levels of 2024", 15.5, MUTED)
    # B: fine-tuning
    headline(X[1], y, "graduation-cap", BLUE, "No clear gain", "Fine-tuning: extra training on German prices", "Average error of Chronos-2 in 2025, € per MWh")
    dy = y + 199
    add(f'<rect x="{X[1] + 24}" y="{dy - 27}" width="{w - 48}" height="54" rx="12" fill="{PAGE}"/>')
    for dx, ic, c, s in ((52, "activity", BLUE, "Chronos-2"), (212, "chart-line", INK, "German prices"), (412, "graduation-cap", BLUE, "Fine-tuned")):
        icon(ic, X[1] + dx, dy, 25, c, 2.3)
        text(X[1] + dx + 20, dy + 6.5, s, 18, INK, True)
    text(X[1] + 183, dy + 8, "+", 25, INK, True, "middle")
    arrow(f"M {X[1] + 368} {dy} L {X[1] + 388} {dy}")
    base, full, bw = y + 392, 118, 92
    level = base - full * m["zs_covariates"] / 11.3
    for k, (n, name, verdict, c) in enumerate((("zs_covariates", "Without", "fine-tuning", BLUE), ("ft_3m", "3 months", "worse", GRAY),
                                               ("ft_12m", "1 year", "no clear change", GRAY), ("ft_48m", "4 years", "no clear change", GRAY))):
        cx, bh = X[1] + 89 + 136 * k, full * m[n] / 11.3
        add(f'<rect x="{cx - bw / 2}" y="{base - bh:.1f}" width="{bw}" height="{bh:.1f}" rx="5" fill="{c}"/>')
        text(cx, base - bh - 10, f"{m[n]:.1f}", 22, INK, True, "middle")
        text(cx, base + 26, name, 19, INK, True, "middle")
        text(cx, base + 49, verdict, 17, MUTED, anchor="middle")
    add(f'<line x1="{X[1] + 28}" x2="{X[1] + w - 28}" y1="{level:.1f}" y2="{level:.1f}" stroke="{INK}" stroke-width="1.8" stroke-dasharray="5 5"/>')
    # C: all models
    headline(X[2], y, "trophy", PURPLE, f"−{won.loc['mix beats lear', 'gain %']:.0f}% error", "Two AI models together beat the standard one",
             f"Final test on 2026, against LEAR (2024: −{gain[2024]:.0f}%, 2025: −{gain[2025]:.0f}%)")
    rows = [("copy", GRAY, "Copy past prices", "naive"), ("network", BROWN, "Neural network", "dnn"), ("sigma", ORANGE, "Standard (LEAR)", "lear"),
            ("activity", BLUE, "Chronos-2", "chronos2"), ("table-2", TEAL, "TabPFN-2", "tabpfn2"), ("merge", PURPLE, "Both together", "mix")]
    room = 152                                              # width of the longest bar
    bars(X[2], y + 217, 232 + room, [(i, c, n, final[k], k == "mix") for i, c, n, k in rows], 232, final["naive"], 41)
    text(X[2] + 232, y + 190, "2026, € per MWh", 17, INK, True)
    for k, r in enumerate(rows):
        text(X[2] + 232 + room * final[r[3]] / final["naive"] + 10, y + 224 + 41 * k, f"{final[r[3]]:.1f}", 20, INK, True)
    for col, yr in ((w - 90, 2024), (w - 28, 2025)):
        text(X[2] + col, y + 190, yr, 17, MUTED, anchor="end")
        for k, r in enumerate(rows):
            text(X[2] + col, y + 224 + 41 * k, f"{err[r[3], yr]:.1f}", 19, MUTED, anchor="end")

    # ---- the years, and the small print
    ty = 1024
    for x, ic, c, years, role in ((56, "database", GRAY, "2018–2023", "History to learn from"), (366, "scale", BLUE, "2024–2025", "Comparing the models"),
                                  (676, "trophy", PURPLE, "2026 (to 26 Dec)", "Final test, scored once")):
        badge(ic, x + 26, ty, 26, c)
        text(x + 64, ty - 4, years, 20, INK, True)
        text(x + 64, ty + 19, role, 18, MUTED)
    arrow(f"M 318 {ty} L 346 {ty}")
    arrow(f"M 628 {ty} L 656 {ty}")
    text(W - 56, ty - 16, "github.com/ROUSenghak/epf-foundation-models", 19, INK, True, "end")
    text(W - 56, ty + 8, "Wind and solar forecasts come out after the auction, so real-world errors would probably be a little higher.", 15.5, MUTED, anchor="end")
    text(W - 56, ty + 29, "Data: Bundesnetzagentur | SMARD.de (CC BY 4.0). Built with PriorLabs-TabPFN. Icons: Lucide.", 15.5, MUTED, anchor="end")

    out = (stage.RESULTS / "figures" / "story" / "28_infographic").resolve()
    page = (f'<!doctype html><meta charset="utf-8"><style>@page{{size:{W}px {H}px;margin:0}}html,body{{margin:0}}svg{{display:block}}</style>'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
            f'font-family="Helvetica Neue, Arial, sans-serif">{"".join(svg)}</svg>')
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "poster.html"
        f.write_text(page, encoding="utf-8")
        base = [CHROME, "--headless", "--disable-gpu", f"--user-data-dir={tmp}/profile", "--hide-scrollbars"]
        for args in ([f"--screenshot={out}.png", f"--window-size={W},{H}", "--force-device-scale-factor=2"],
                     [f"--print-to-pdf={out}.pdf", "--no-pdf-header-footer"]):
            subprocess.run([*base, *args, f.as_uri()], check=True, capture_output=True, timeout=90)
    print("saved", out)


if __name__ == "__main__":
    main()
