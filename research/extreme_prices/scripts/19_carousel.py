"""Six landscape pages (4:3) for a document post, in the style of the main study's carousel. Every number is read from the results.

    PYTHONPATH=src:research/extreme_prices/src .venv/bin/python research/extreme_prices/scripts/19_carousel.py     # communication/carousel.pdf
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages

from extreme.paths import HERE, METRICS, REPO, TABLES
from extreme.setup import event, forecast, market

FONTS = REPO / "scripts" / "fonts"
for f in FONTS.glob("*.ttf"):
    font_manager.fontManager.addfont(f)
face = lambda n: font_manager.FontProperties(fname=FONTS / f"{n}.ttf")
TITLE, SEMI, BODY, STRONG = face("IBMPlexSans-700"), face("IBMPlexSans-600"), face("Inter-400"), face("Inter-600")
NAVY, SLATE, RULE, LETTER, PURPLE, LILAC, GREY, EDGE = "#14213d", "#4a5670", "#dfe3ea", "#7440a8", "#916cb4", "#e4d9ee", "#bdbdbd", "#333333"
HIGH, NEG, REAL = "#d1495b", "#2c6fbb", "#253746"
plt.rcParams.update({"font.family": "Inter", "font.weight": 400, "font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 13.5, "ytick.labelsize": 13.5, "axes.linewidth": 1, "axes.labelcolor": NAVY, "text.color": NAVY,
                     "xtick.color": NAVY, "ytick.color": NAVY, "axes.edgecolor": NAVY, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "axes.axisbelow": True, "figure.constrained_layout.use": False, "pdf.fonttype": 42})
W, H, M, PAGES = 11.0, 8.25, 0.5, 6
PANEL = (W - 2 * M - 0.5) / 2
RIGHT = M + PANEL + 0.5


def put(fig, x, y, s, font, size, color=NAVY, **kw):
    return fig.text(x / W, y / H, s, fontproperties=font, fontsize=size, color=color, **kw)


def paragraph(fig, x, y, s, size=14, step=0.27, width=PANEL - 0.12, font=BODY, color=NAVY):
    r, line, lines = fig.canvas.get_renderer(), "", []
    for word in s.split():
        t = put(fig, 0, 0, f"{line} {word}".strip(), font, size)
        wide = t.get_window_extent(r).width > width * fig.dpi
        t.remove()
        if wide:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    for k, s in enumerate([*lines, line]):
        put(fig, x, y - k * step, s, font, size, color)
    return y - (len(lines) + 1) * step


def frame(n, title, sub, source="Data: Bundesnetzagentur, SMARD.de (CC BY 4.0)."):
    fig = plt.figure(figsize=(W, H), facecolor="white")
    put(fig, M, 7.5, title, TITLE, 27)
    put(fig, M, 7.06, sub, BODY, 15.5, SLATE)
    for y in (6.8, 0.62):
        fig.add_artist(plt.Line2D([M / W, 1 - M / W], [y / H] * 2, color=RULE, lw=1.2))
    put(fig, M, 0.32, source, BODY, 11, SLATE)
    put(fig, W - M, 0.32, f"{n}/{PAGES}", BODY, 11, SLATE, ha="right")
    return fig


def head(fig, x, letter, heading):
    put(fig, x, 6.36, letter, SEMI, 18, LETTER)
    put(fig, x + 0.3, 6.36, heading, SEMI, 16.5)


def chart(fig, x, left=0.8, right=PANEL, bottom=2.75, top=6.08):
    return fig.add_axes(((x + left) / W, bottom / H, (right - left) / W, (top - bottom) / H))


md = market()
P, days = md.price, md.days
mix, q = forecast("mix")
yh, u, _ = event("high")
yn = event("neg")[0]


def day(ax, d, limit, color):
    ax.fill_between(range(24), q[d, :, 0], q[d, :, 8], color=LILAC, lw=0)
    ax.plot(mix[d], color=PURPLE, lw=2.4)
    ax.plot(P[d], color=REAL, lw=2.6)
    ax.axhline(limit, color=color, lw=1.6, ls="--")
    ax.set(xlim=(0, 23), xticks=range(0, 24, 4), xlabel="Hour of the day", ylabel="Price (€/MWh)")


def page1():
    fig = frame(1, "Some electricity prices are extreme", "My price forecasts were good on average, but they missed hours like these.")
    a, b = md.pos("2025-01-20"), md.pos("2026-05-01")
    head(fig, M, "a", "A price spike, 20 January 2025")
    ax = chart(fig, M)
    day(ax, a, u[a], HIGH)
    ax.set_ylim(0, 640)
    for x, y, s, c, ha in ((15.6, 545, "Real price", REAL, "right"), (12, 90, "Forecast", PURPLE, "center"), (12.2, 420, "Limit", HIGH, "center")):
        ax.text(x, y, s, color=c, fontproperties=STRONG, fontsize=14, ha=ha)
    paragraph(fig, M, 1.62, f"At 17:00 the price reached €{P[a, 17]:.0f}/MWh. The forecast was €{mix[a, 17]:.0f}. Above the dashed line, I call a price extreme.")
    head(fig, RIGHT, "b", "Below zero, 1 May 2026")
    ax = chart(fig, RIGHT)
    day(ax, b, 0, NEG)
    ax.text(5.2, -330, "Real price", color=REAL, fontproperties=STRONG, fontsize=14)
    ax.text(16.8, -75, "Forecast", color=PURPLE, fontproperties=STRONG, fontsize=14)
    paragraph(fig, RIGHT, 1.62, f"At 13:00 it fell to −€{-P[b, 13]:.0f}/MWh. So I asked a simpler question: can we at least know the day before that something extreme is likely?")
    return fig


def page2():
    fig = frame(2, "Extreme prices are not random", "They have favourite hours, and they come in groups.")
    keep = days >= "2024-01-01"
    head(fig, M, "c", "When they happen, 2024 to 2026")
    ax = chart(fig, M, left=0.65)
    h, n = yh[keep].sum(0), yn[keep].sum(0)
    ax.bar(np.arange(24), 100 * n / n.sum(), 0.8, color=NEG, alpha=0.9)
    ax.bar(np.arange(24), 100 * h / h.sum(), 0.8, color=HIGH, alpha=0.9)
    ax.set(xticks=range(0, 24, 4), xlabel="Hour of the day", ylabel="Share of extreme hours (%)", ylim=(0, 28))
    ax.text(12.5, 1.04 * (100 * n / n.sum()).max() + 0.6, "Negative", color=NEG, fontproperties=STRONG, fontsize=14, ha="center")
    ax.text(19.5, 1.04 * (100 * h / h.sum()).max() + 0.6, "High", color=HIGH, fontproperties=STRONG, fontsize=14, ha="center")
    paragraph(fig, M, 1.62, "High prices like the evening. Negative prices like a sunny midday.")
    c = pd.read_csv(TABLES / "clustering.csv").set_index("event")
    head(fig, RIGHT, "d", "Is the next day extreme too?")
    ax = chart(fig, RIGHT, left=0.65)
    for k, (e, col) in enumerate((("high", HIGH), ("neg", NEG))):
        for j, (v, cc) in enumerate(((c.loc[e, "random_%"], GREY), (c.loc[e, "next_day_also_%"], col))):
            ax.bar(3 * k + j, v, 0.86, color=cc, ec=EDGE, lw=0.8)
            ax.text(3 * k + j, v + 1, f"{v:.0f}%", ha="center", fontproperties=STRONG, fontsize=15)
            ax.text(3 * k + j, 1.5, ("by\nchance", "in\nreality")[j], ha="center", fontsize=12.5, color=NAVY if j == 0 else "white")
    ax.set(xticks=[0.5, 3.5], xticklabels=["After a high-price day", "After a negative day"], yticks=[], ylim=(0, 58))
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    paragraph(fig, RIGHT, 1.62, "From 2019 to 2026, about three times as often as by chance. “High” means above 99% of the prices of the last 90 days.")
    return fig


def page3():
    fig = frame(3, "I trained special detectors. No clear gain.", "Asking a good price forecast how close it is to the limit worked about as well.")
    H1 = pd.read_csv(METRICS / "hypothesis_tests.csv").set_index("id")
    for x, letter, e, name, key, col, share in ((M, "e", "high", "Finding high prices, 2026", "H1", HIGH, 1.9), (RIGHT, "f", "neg", "Finding negative prices, 2026", "H1n", NEG, 5.3)):
        t = pd.read_csv(METRICS / f"detection_{e}_B.csv").set_index("score").AP
        head(fig, x, letter, name)
        ax = chart(fig, x, left=1.75)
        rows = [("Copy a past day", t["naive: point"], GREY), ("LEAR forecast", t["lear: point"], GREY), ("My forecast", t["mix: point"], PURPLE), ("Trained detector", t["CLASSIFIER (selected)"], col)]
        for k, (lab, v, c) in enumerate(rows):
            ax.barh(-k, v, 0.66, color=c, ec=EDGE, lw=0.8)
            ax.text(v + 0.015, -k, f"{v:.2f}", va="center", fontproperties=STRONG, fontsize=15)
        ax.set(yticks=-np.arange(4), yticklabels=[r[0] for r in rows], xlim=(0, 1.1), xticks=[0, 0.5, 1], xlabel="Score (1 = perfect)")
        ax.tick_params(axis="y", length=0, labelsize=14.5)
    paragraph(fig, M, 1.62, "With only 52 high-price days in 2026, a small gain cannot be ruled out. My planned test was inconclusive.")
    paragraph(fig, RIGHT, 1.62, "Here the answer is clearer: no useful gain. The score is average precision. Guessing would give 0.02 for high and 0.05 for negative prices.")
    return fig


def page4():
    fig = frame(4, "Four other ideas didn’t clearly help either", "I wrote down the rules first, then tested on 2026.")
    r = pd.read_csv(METRICS / "regimes_evaluation.csv").set_index("model")
    b = pd.read_csv(METRICS / "battery_evaluation.csv").query("assumption == 'base'").set_index("forecast")["capture %"]
    rows = [("When two AI models disagree", "Is that a warning? Hardly beyond what their forecasts already say. The detector did not find more."),
            ("Extreme value theory", "The maths of rare events. It gave the same probabilities as simply counting past forecast errors."),
            ("Separate rules for extreme hours", f"The error in high-price hours fell by {100 * (1 - r.loc['soft', 'MAE high'] / r.loc['mix', 'MAE high']):.0f}%, but the other hours got worse. Overall, no gain."),
            ("A battery that knows about extremes", f"In a simulation it earned no more. The plain forecast already reached {b['mix']:.0f}% of the best possible result.")]
    for k, (name, text) in enumerate(rows):
        y = 6.15 - 1.36 * k
        fig.add_artist(plt.Rectangle((M / W, (y - 0.62) / H), 0.09 / W, 0.88 / H, color=GREY, transform=fig.transFigure))
        paragraph(fig, M + 0.3, y, name, 18, 0.36, 3.5, SEMI)
        paragraph(fig, 4.6, y, text, 15.5, 0.31, W - M - 4.6)
        if k < 3:
            fig.add_artist(plt.Line2D([M / W, 1 - M / W], [(y - 0.9) / H] * 2, color=RULE, lw=0.9))
    return fig


def page5():
    fig = frame(5, "What helped: knowing tomorrow’s wind and sun in time", "The official forecast comes out after the auction. Weather forecasts are there before.", "Data: Bundesnetzagentur, SMARD.de (CC BY 4.0). Weather: Open-Meteo (CC BY 4.0).")
    t = pd.read_csv(METRICS / "information_timing.csv")
    d = t[t.score == "direct"].set_index(["event", "information"])
    order, labs = ["strict", "strict + weather", "retrospective"], ["No wind or\nsun forecast", "Weather data,\nin time", "Official\nforecast, late"]
    for x, letter, name, v, fmt, lab, top, cols in ((M, "g", "Finding high prices, 2026", d.loc["high"].AP[order], "{:.2f}", "Score (1 = perfect)", 1.0, (GREY, HIGH, "#ecb3ba")),
                                                    (RIGHT, "h", "Error of the price forecast, 2026", d.loc["high"]["MAE of Chronos-2"][order], "{:.1f}", "Average error (€/MWh)", 28, (GREY, PURPLE, "#d3c4e1"))):
        head(fig, x, letter, name)
        ax = chart(fig, x, left=0.75, bottom=2.95)
        for k, z in enumerate(v):
            ax.bar(k, z, 0.7, color=cols[k], ec=EDGE, lw=0.8)
            ax.text(k, z + 0.02 * top, fmt.format(z), ha="center", fontproperties=STRONG, fontsize=16)
        ax.set(xticks=range(3), xticklabels=labs, ylabel=lab, ylim=(0, top))
        ax.tick_params(axis="x", length=0)
    m = d.loc["high"]["MAE of Chronos-2"]
    paragraph(fig, M, 1.75, "Same AI model (Chronos-2) each time, only the inputs change. None of my other ideas came close to this jump.")
    paragraph(fig, RIGHT, 1.75, f"In my first project I used the late forecast and wrote that real errors would be “a little higher”. For Chronos-2 they are {100 * (m['strict'] / m['retrospective'] - 1):.0f}% higher without it, {100 * (m['strict + weather'] / m['retrospective'] - 1):.0f}% with weather data.")
    return fig


def page6():
    a = pd.read_csv(METRICS / "alerts_high_W.csv").query("score == 'CLASSIFIER (selected)'").iloc[0]
    found, total = a.days_detected.split("/")
    fig = frame(6, "An early warning is possible. It is not magic.", "The alarm for high prices in 2026, using only data available before the auction.", "Data: Bundesnetzagentur, SMARD.de (CC BY 4.0). Weather: Open-Meteo (CC BY 4.0).")
    head(fig, M, "i", "High-price days")
    ax = chart(fig, M, left=0.05, bottom=3.0)
    for k in range(int(total)):
        ax.add_patch(plt.Rectangle((k % 9, -(k // 9)), 0.84, 0.84, color=HIGH if k < int(found) else "white", ec=EDGE, lw=0.9))
    ax.set(xlim=(-0.1, 9), ylim=(-5.2, 1))
    ax.axis("off")
    paragraph(fig, M, 2.6, f"The alarm caught at least one extreme hour on {found} of {total} days. About 4 in 10 alarm hours were right ({100 * a.precision:.0f}%)." if 0.36 <= a.precision <= 0.44 else "", 15.5, 0.31)
    paragraph(fig, M, 1.4, f"It also warned on {round(a.false_alarm_days_per_30d * 12)} other days, when no high price came.", 15.5, 0.31)
    s = pd.read_csv(TABLES / "spike_2025_01_20.csv")
    hit = int(s["alarm hours"].notna().sum())
    head(fig, RIGHT, "j", "And the spike of 20 January 2025?")
    y = paragraph(fig, RIGHT, 5.85, f"I compared {len(s)} ways to raise an alarm. Only {hit} would have flagged it, and only just.", 15.5, 0.31, PANEL)
    y = paragraph(fig, RIGHT, y - 0.25, "The evening looked tight, with high demand and little wind and sun. But most hours like that had stayed calm before.", 15.5, 0.31, PANEL)
    y = paragraph(fig, RIGHT, y - 0.25, "Power plant outages may explain some of these surprises. My models did not know about them.", 15.5, 0.31, PANEL)
    y = paragraph(fig, RIGHT, y - 0.25, "What I take from it: first look for information that arrives in time. Then think about a cleverer model.", 15.5, 0.31, PANEL, STRONG)
    return fig


out = HERE / "communication"
with PdfPages(out / "carousel.pdf") as pdf:
    for k, page in enumerate((page1, page2, page3, page4, page5, page6), 1):
        fig = page()
        pdf.savefig(fig)
        fig.savefig(out / f"carousel_{k}.png", dpi=200)
        plt.close(fig)
print("carousel written")
