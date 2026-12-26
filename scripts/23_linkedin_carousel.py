"""Six landscape pages (4:3) for a LinkedIn document post, at most two charts per page.

    PYTHONPATH=src python scripts/23_linkedin_carousel.py   # writes results/DE_RECENT/figures/story/31_linkedin_carousel.pdf

Charts and colours follow 21_paper_style_story.py, redrawn larger so that they can be read on a phone. Fonts: IBM Plex Sans and Inter
(scripts/fonts, Open Font License). The 2026 numbers are read from the final test; all others are computed from the forecasts.
"""
import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import gaussian_kde

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("story", HERE / "21_paper_style_story.py")
story = importlib.util.module_from_spec(spec)
spec.loader.exec_module(story)
MD, P, T, POS, CH25, DAYS, YEARS = story.MD, story.P, story.T, story.POS, story.CH25, story.DAYS, story.YEARS
PURPLE, GREY, EDGE, ORANGE, GREEN, LILAC, REAL = story.PURPLE, story.GREY, story.EDGE, story.ORANGE, story.GREEN, story.LILAC, story.REAL

for f in (HERE / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(f)
face = lambda name: font_manager.FontProperties(fname=HERE / "fonts" / f"{name}.ttf")
TITLE, SEMI, BODY, STRONG = face("IBMPlexSans-700"), face("IBMPlexSans-600"), face("Inter-400"), face("Inter-600")
NAVY, SLATE, RULE, LETTER = "#14213d", "#4a5670", "#dfe3ea", "#7440a8"
plt.rcParams.update({"font.family": "Inter", "font.weight": 400, "font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 14, "ytick.labelsize": 14,
                     "axes.linewidth": 1, "xtick.major.size": 4, "ytick.major.size": 4, "axes.labelcolor": NAVY, "text.color": NAVY,
                     "xtick.color": NAVY, "ytick.color": NAVY, "axes.edgecolor": NAVY, "grid.color": "#e6e6e6"})
W, H, M = 11.0, 8.25, 0.5
PANEL = (W - 2 * M - 0.5) / 2                               # width of one of two charts
WIDE, PAGES = 6.3, 6                                        # width of a single chart, number of pages
AVERAGE = "50/50 average"
RAW = story.config.DATA_DIR / "smard" / "cache" / "smard_4169_2018-10-01_2025-12-31.parquet"      # downloaded by 01_prepare_data.py


def put(fig, x, y, s, font, size, color=NAVY, **kw):
    return fig.text(x / W, y / H, s, fontproperties=font, fontsize=size, color=color, **kw)


def paragraph(fig, x, y, s, font, size, color, step, width):
    """Text wrapped to a width in inches, first line at height y."""
    renderer, line, lines = fig.canvas.get_renderer(), "", []
    for word in s.split():
        probe = put(fig, 0, 0, f"{line} {word}".strip(), font, size)
        wide = probe.get_window_extent(renderer).width > width * fig.dpi
        probe.remove()
        if wide:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    for k, s in enumerate([*lines, line]):
        put(fig, x, y - k * step, s, font, size, color)
    return y - (len(lines) + 1) * step                       # where the next paragraph can start


def frame(n, title, sub):
    """An empty page: title, one line of context, two rules, source and page number."""
    fig = plt.figure(figsize=(W, H))
    put(fig, M, 7.5, title, TITLE, 27)
    put(fig, M, 7.06, sub, BODY, 15.5, SLATE)
    for y in (6.8, 0.62):
        fig.add_artist(plt.Line2D([M / W, 1 - M / W], [y / H] * 2, color=RULE, lw=1.2))
    put(fig, M, 0.32, "Data: Bundesnetzagentur, SMARD.de (CC BY 4.0).", BODY, 11, SLATE)
    put(fig, W - M, 0.32, f"{n}/{PAGES}", BODY, 11, SLATE, ha="right")
    return fig


def head(fig, x, letter, heading):
    put(fig, x, 6.36, letter, SEMI, 18, LETTER)
    put(fig, x + 0.3, 6.36, heading, SEMI, 16.5)


def two_charts(n, title, sub, letters, left, right):
    fig = frame(n, title, sub)
    for k, draw in enumerate((left, right)):
        x = M + k * (PANEL + 0.5)
        heading, note = draw(fig, x)
        head(fig, x, letters[k], heading)
        paragraph(fig, x, 1.62, note, BODY, 14, NAVY, 0.27, PANEL - 0.12)
    return fig


def one_chart(n, title, sub, letter, draw, notes):
    """One wide chart, with short notes beside it."""
    fig = frame(n, title, sub)
    head(fig, M, letter, draw(fig, M, WIDE, 1.6)[0])
    y = 5.85
    for note in notes:
        y = paragraph(fig, M + WIDE + 0.5, y, note, BODY, 15.5, NAVY, 0.31, W - 2 * M - WIDE - 0.5) - 0.3
    return fig


def models(n, title, sub):
    """A plain table of the models."""
    fig = frame(n, title, sub)
    rows = [("Specialised", "LEAR", "Built for electricity prices. Retrained every week.", ORANGE),
            ("Deep learning", "Neural network", "Learns only from German market data. Also retrained every week.", GREY),
            ("Pre-trained", "Chronos-2, TabPFN-2", "General models, not built for electricity prices. They read past prices as examples, without being retrained.", PURPLE),
            ("Reference", "Naive", "Copies the prices of the day before, or of the week before.", "#e3e3e3")]
    for k, (kind, name, text, c) in enumerate(rows):
        y = 6.15 - 1.36 * k
        fig.add_artist(plt.Rectangle((M / W, (y - 0.62) / H), 0.09 / W, 0.88 / H, color=c, transform=fig.transFigure))
        put(fig, M + 0.3, y, kind, SEMI, 19)
        put(fig, M + 0.3, y - 0.4, name, BODY, 15.5, SLATE)
        paragraph(fig, 4.1, y, text, BODY, 15.5, NAVY, 0.31, W - M - 4.1)
        if k < 3:
            fig.add_artist(plt.Line2D([M / W, 1 - M / W], [(y - 0.9) / H] * 2, color=RULE, lw=0.9))
    return fig


def chart(fig, x, left=0.8, right=PANEL, bottom=2.75, top=6.08):
    """Axes inside the panel that starts at x."""
    return fig.add_axes(((x + left) / W, bottom / H, (right - left) / W, (top - bottom) / H))


def ranked(ax, rows, room=1.13, inside=False):
    """Horizontal bars with the value at the end. rows = [(name, value, colour)], best at the bottom."""
    for k, (name, v, c) in enumerate(rows):
        ax.barh(-k, v, 0.68, color=c, ec=EDGE, lw=0.8)
        gap = 0.012 * max(r[1] for r in rows)
        ax.text(v - 1.5 * gap if inside else v + gap, -k, f"{v:.1f}", va="center", ha="right" if inside else "left",
                color="white" if inside and c == PURPLE else NAVY, fontproperties=STRONG, fontsize=15)
    ax.set_yticks(-np.arange(len(rows)), [r[0] for r in rows], fontsize=15)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, room * max(r[1] for r in rows))
    ax.set_xlabel("Mean absolute error (€/MWh)")


def carpet(fig, x0):
    keep = MD.days >= "2019-01-01"
    days = MD.days[keep]
    gap = pd.DataFrame(MD.price - MD.price.mean(1, keepdims=True), index=MD.days).rolling(15, center=True, min_periods=5).mean()[keep].to_numpy()
    summer = {y: MD.price[(MD.days.year == y) & MD.days.month.isin(range(4, 10))] for y in (2019, 2025)}
    cheap = {y: 100 * (1 - v[:, 12:15].mean() / v.mean()) for y, v in summer.items()}
    ax = chart(fig, x0, left=0.7, right=PANEL - 0.85)
    cmap = LinearSegmentedColormap.from_list("div", ["#00395a", "#0072b2", "#8fc1de", "#f0f0f0", "#eeb28c", "#d55e00", "#6e3000"])
    im = ax.imshow(gap.T, aspect="auto", origin="lower", cmap=cmap, vmin=-80, vmax=80, interpolation="bilinear", extent=[0, len(days), 0, 24])
    starts = [int(np.argmax(days.year == y)) for y in range(2019, 2026)]
    for s in starts[1:]:
        ax.axvline(s, color="white", lw=1)
    ax.set_xticks([s + 182 for s in starts], [f"’{y % 100}" for y in range(2019, 2026)])
    ax.set_yticks(range(0, 25, 6))
    ax.set_ylabel("Hour of the day")
    cb = fig.colorbar(im, cax=chart(fig, x0, PANEL - 0.68, PANEL - 0.54, 3.0, 5.6), ticks=[-80, -40, 0, 40, 80])
    cb.ax.set_yticklabels(["−80", "−40", "0", "+40", "+80"], fontsize=12.5)
    cb.ax.set_title("€/MWh", fontsize=12.5, pad=9, loc="left")
    cb.outline.set_visible(False)
    return ("Price compared with the day’s average",
            f"From April to September, 12:00–15:00 was {cheap[2019]:.0f}% cheaper than the average hour in 2019. In 2025, it was {cheap[2025]:.0f}% cheaper.")


def renewables(fig, x0):
    x, y = MD.covariates["res_fc"][POS[2025]].ravel() / 1000, T[2025].ravel()
    # counted on the raw prices: the 24-hour table averages the repeated hour when the clocks go back, which hides one hour in 2019
    raw = pd.read_parquet(RAW)["value"].tz_convert("Europe/Berlin")
    below = {k: int((raw[raw.index.year == k] < 0).sum()) for k in (2019, 2025)}
    lo, hi = -60, 260
    ax = chart(fig, x0)
    gx, gy = np.meshgrid(np.linspace(0, np.ceil(x.max()), 160), np.linspace(lo, hi, 160))
    z = gaussian_kde(np.vstack([x, np.clip(y, lo - 40, hi + 40)]), bw_method=0.16)(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    ax.contourf(gx, gy, z, levels=np.unique(np.r_[np.quantile(z[z > z.max() * 0.004], np.linspace(0, 1, 13)), z.max() * 1.001]), cmap=story.PURPLES)
    med = pd.Series(y).groupby(pd.cut(x, np.arange(0, 75, 5)), observed=True).agg(["median", "size"])
    med = med[med["size"] >= 50]["median"]
    ax.plot([b.mid for b in med.index], med, color=ORANGE, lw=2.4, marker="o", ms=8, mec="white", mew=1.1)
    ax.annotate("Median price", (37.5, med.iloc[7]), (43, 118), fontsize=14.5, color=ORANGE, fontproperties=STRONG)
    ax.axhline(0, color="#444444", lw=1, ls="--")
    ax.set(xlim=(0, gx.max()), ylim=(lo, hi), xlabel="Wind + solar forecast (GW)", ylabel="Price (€/MWh)")
    return ("Price and wind + solar forecast, 2025",
            f"With a lot of wind and sun, prices fall to around zero. They were below zero for {below[2025]} hours in 2025, up from {below[2019]} in 2019.")


def inputs(fig, x0, width=PANEL, bottom=2.75):
    e = {k: np.abs(p - T[2025]).mean() for k, p in {"uni": CH25["chronos2_zs_univariate"], "zs": P["chronos2", 2025], "lear": P["lear", 2025],
                                                     **{m: CH25[f"chronos2_ft_{m}m"] for m in (3, 12, 48)}}.items()}
    ax = chart(fig, x0, left=1.75, right=width, bottom=bottom)
    ranked(ax, [("Past prices only", e["uni"], GREY), ("+ demand, wind,\nsolar forecasts", e["zs"], LILAC),
                *((f"+ fine-tuned,\n{m} months", e[m], GREY) for m in (3, 12, 48))], room=1.07, inside=True)
    ax.set_xticks(range(0, 16, 5))
    ax.axvline(e["lear"], color=ORANGE, lw=1.8, ls="--")
    ax.text(e["lear"] + 0.25, -4.33, f"LEAR {e['lear']:.1f}", color=ORANGE, fontproperties=STRONG, fontsize=14.5, va="center")
    ax.set_ylim(-4.6, 0.5)
    return ("Error of Chronos-2 in 2025",
            f"Fine-tuning Chronos-2 on German prices brought no clear gain. Adding demand, wind and solar forecasts cut its error by "
            f"{100 * (1 - e['zs'] / e['uni']):.0f}%.")


def lead(fig, x0, width=PANEL, bottom=2.75):
    ref = np.abs(story.both("lear") - story.TRUTH).mean(1)
    gain = {m: ref - np.abs(story.both(m) - story.TRUTH).mean(1) for m in ("mix", "tabpfn2", "chronos2")}
    month = pd.Series(gain["mix"], DAYS).groupby([DAYS.year, DAYS.month]).sum()
    assert (month > 0).all() and len(month) == 24
    ax = chart(fig, x0, left=0.95, right=width - 1.5, bottom=bottom)
    x = np.arange(len(DAYS))
    for m, c, name in (("mix", PURPLE, AVERAGE), ("tabpfn2", GREEN, "TabPFN-2"), ("chronos2", "#8a75a6", "Chronos-2")):
        v = np.cumsum(gain[m])
        ax.plot(x, v, color=c if m != "chronos2" else LILAC, lw=2.8 if m == "mix" else 2)
        ax.text(len(x) + 12, v[-1], name, color=c, fontproperties=STRONG, fontsize=14.5, va="center")
    ax.axhline(0, color=ORANGE, lw=2)
    ax.text(len(x) + 12, 0, "LEAR", color=ORANGE, fontproperties=STRONG, fontsize=14.5, va="center")
    ax.set_xticks([int(np.argmax(DAYS == d)) for d in pd.to_datetime(["2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01"])],
                  ["Jan\n2024", "Jul", "Jan\n2025", "Jul"])
    ax.set(xlim=(0, len(x)), ylabel="Sum of daily errors avoided (€/MWh)")
    ax.grid(True, axis="y")
    return ("Error avoided compared with LEAR",
            "The average beat LEAR, a standard benchmark, in all 24 months. In 2025, TabPFN-2 alone was almost as good.")


def quantiles():
    """The nine quantiles of the 50/50 average for every hour of 2025: each quantile is the mean of the two models."""
    fc = story.FC
    frames = [fc[fc.model == "chronos2_zs_covariates"], pd.read_parquet(story.stage.RESULTS / "second_year" / "tabpfn2_2025.parquet")]
    return sum(f.sort_values(["day", "hour"])[story.config.QCOLS].to_numpy() for f in frames) / 2


TINTS = ("#e6dcf0", "#d0bfe2", "#b79fd2", "#9d7dc0")          # 80%, 60%, 40% and 20% range


def fan(fig, x0):
    q, real, point, days = quantiles(), T[2025].ravel(), P["mix", 2025].ravel(), MD.days[POS[2025]]
    mondays = [i for i in range(len(days) - 6) if days[i].weekday() == 0]
    err = [np.abs(real[24 * i:24 * i + 168] - point[24 * i:24 * i + 168]).mean() for i in mondays]
    i = mondays[int(np.argsort(err)[len(err) // 2])]         # the week with the median error
    s, x = slice(24 * i, 24 * i + 168), np.arange(168)
    hit = 100 * np.mean((real >= q[:, 0]) & (real <= q[:, -1]))
    ax = chart(fig, x0)
    for k, c in enumerate(TINTS):
        ax.fill_between(x, q[s, k], q[s, -1 - k], color=c, lw=0)
    ax.plot(x, real[s], color=REAL, lw=2)
    ax.set(xlim=(0, 167), ylim=(0, None), ylabel="Price (€/MWh)")
    ax.set_xticks(np.arange(12, 168, 24), [f"{d:%a}" for d in days[i:i + 7]])
    ax.tick_params(axis="x", length=0)
    ax.grid(True, axis="y")
    ax.text(100, 0.93, "Real price", color=REAL, fontproperties=STRONG, fontsize=14.5, transform=ax.get_xaxis_transform())
    ax.text(100, 0.85, "Forecast range", color=PURPLE, fontproperties=STRONG, fontsize=14.5, transform=ax.get_xaxis_transform())
    return (f"A typical week, {days[i]:%-d} to {days[i + 6]:%-d %B %Y}",
            f"8 in 10 prices should fall inside the whole shaded band (the 80% range). Over all of 2025, {hit:.0f}% did.")


def coverage(fig, x0):
    hit = pd.read_csv(story.stage.RESULTS / "final_test_2026" / "scores.csv", index_col=0)["80% range hit"]
    ax = chart(fig, x0, left=1.65)
    for k, (name, m, c) in enumerate((("Chronos-2", "chronos2", LILAC), ("TabPFN-2", "tabpfn2", GREEN), (AVERAGE, "mix", PURPLE))):
        ax.barh(-k, hit[m], 0.6, color=c, ec=EDGE, lw=0.8)
        ax.text(hit[m] - 2, -k, f"{hit[m]:.0f}%", va="center", ha="right", fontproperties=STRONG, fontsize=15, color=NAVY if c == LILAC else "white")
    ax.axvline(80, color=NAVY, lw=1.8, ls="--")
    ax.text(78, 0.62, "Target 80%", ha="right", va="center", fontproperties=STRONG, fontsize=14.5)
    ax.set_yticks([0, -1, -2], ["Chronos-2", "TabPFN-2", AVERAGE], fontsize=15)
    ax.tick_params(axis="y", length=0)
    ax.set(xlim=(0, 100), ylim=(-2.5, 0.85), xticks=range(0, 81, 20), xlabel="Real prices inside the range (%)")
    assert abs(hit["mix"] - 80) < 1 and hit["chronos2"] < 75
    return ("Did the 80% range hold in 2026?",
            f"For the average, almost exactly: {hit['mix']:.1f}% of real prices were inside. Chronos-2 alone was too sure of itself, with {hit['chronos2']:.1f}%.")


def spike(fig, x0):
    k = int(T[2025].max(1).argmax())
    real, mix, lear, h = T[2025][k], P["mix", 2025][k], P["lear", 2025][k], np.arange(24)
    top_hour, day = int(real.argmax()), MD.days[POS[2025][k]]
    best = max(("naive", "dnn", "lear", "chronos2", "tabpfn2", "mix"), key=lambda m: P[m, 2025][k, top_hour])
    assert all(P[m, 2025][k, top_hour] < real.max() / 2 for m in ("naive", "dnn", "lear", "chronos2", "tabpfn2", "mix"))
    ax = chart(fig, x0)
    q = quantiles().reshape(-1, 24, 9)[k]
    ax.fill_between(h, q[:, 0], q[:, -1], color=TINTS[0], lw=0)
    ax.plot(h, lear, color=ORANGE, lw=2.2, ls="--")
    ax.plot(h, mix, color=PURPLE, lw=2.6)
    ax.plot(h, real, color=REAL, lw=2.8)
    ax.text(16.1, 520, "Real price", color=REAL, fontproperties=STRONG, fontsize=14.5, ha="right")
    ax.text(12, 95, AVERAGE, color=PURPLE, fontproperties=STRONG, fontsize=14.5, ha="center")
    ax.text(12, 225, "LEAR", color=ORANGE, fontproperties=STRONG, fontsize=14.5, ha="center")
    ax.set(xlim=(0, 23), ylim=(0, 620), xlabel="Hour of the day", ylabel="Price (€/MWh)")
    ax.set_xticks(range(0, 24, 4))
    ax.grid(True)
    return (f"Largest price spike of 2025, {day:%-d %B}",
            f"At {top_hour}:00 the price reached €{real.max():.0f}/MWh. The average predicted €{mix[top_hour]:.0f}, with an 80% range of "
            f"€{q[top_hour, 0]:.0f} to €{q[top_hour, -1]:.0f}. No model came close.")


def final_test(fig, x0):
    folder = story.stage.RESULTS / "final_test_2026"
    mae = pd.read_csv(folder / "scores.csv", index_col=0)["MAE"]
    won = pd.read_csv(folder / "comparisons.csv", index_col=0).loc["mix beats lear"]
    assert won["result"] == "yes"
    ax = chart(fig, x0, left=1.65)
    ranked(ax, [("Naive", mae["naive"], GREY), ("LEAR", mae["lear"], ORANGE), ("Neural network", mae["dnn"], GREY), ("Chronos-2", mae["chronos2"], GREY),
                ("TabPFN-2", mae["tabpfn2"], GREY), (AVERAGE, mae["mix"], PURPLE)], room=1.2)
    return ("Final test error, 1 Jan to 26 Dec 2026",
            "I fixed the rules first. The wind and solar forecasts I used come out after the auction, so errors in real use would "
            "probably be a little higher.")


if __name__ == "__main__":
    out = story.stage.RESULTS / "figures" / "story" / "31_linkedin_carousel.pdf"
    gain = pd.read_csv(story.stage.RESULTS / "final_test_2026" / "comparisons.csv", index_col=0).loc["mix beats lear", "gain %"]
    err = {k: np.abs(p - T[2025]).mean() for k, p in {"uni": CH25["chronos2_zs_univariate"], "zs": P["chronos2", 2025], "mix": P["mix", 2025]}.items()}
    cut = 100 * (1 - err["zs"] / err["uni"])
    pct = [100 * (1 - np.abs(P["mix", y] - T[y]).mean() / np.abs(P["lear", y] - T[y]).mean()) for y in YEARS]
    pages = [
        lambda: two_charts(1, "In Germany, electricity can cost less than nothing", "I wanted to know if pre-trained AI models could forecast prices like these.",
                           "ab", carpet, renewables),
        lambda: models(2, "I compared three kinds of models", "All of them predict the 24 hourly prices of the next day."),
        lambda: one_chart(3, "My first idea was fine-tuning. It didn’t help.", "Better inputs did: the demand, wind and solar forecasts.", "c", inputs,
                          ["Fine-tuning means training Chronos-2 a bit more, here on German prices.",
                           "With 3 months of data it got worse. With 12 or 48 months, almost nothing changed.",
                           f"Adding demand, wind and solar forecasts cut the error by {cut:.0f}%."]),
        lambda: one_chart(4, "Then I averaged two different models", "Half Chronos-2, half TabPFN-2.", "d", lead,
                          ["A rising line means a lower error than LEAR.",
                           f"The average beat LEAR in all 24 months. Its error was {pct[0]:.0f}% lower in 2024 and {pct[1]:.0f}% lower in 2025.",
                           "In 2025, TabPFN-2 alone was almost as good."]),
        lambda: two_charts(5, "The forecast also says how sure it is", "The range usually holds, but an extreme spike can land far outside it.", "ef", fan, spike),
        lambda: two_charts(6, "Finally, I tested it on 2026, only once", f"The average had {gain:.0f}% lower error than LEAR, and its range held up too.",
                           "gh", final_test, coverage)]
    assert len(pages) == PAGES
    with PdfPages(out, metadata={"Title": "Forecasting German electricity prices with pre-trained models"}) as pdf:
        for draw in pages:
            fig = draw()
            pdf.savefig(fig, facecolor="white")
            plt.close(fig)
    print("saved", out)
