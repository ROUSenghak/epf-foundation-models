"""Portrait image (4:5) for a LinkedIn post, readable on a phone. Same style and numbers as 19_infographic.py.

    PYTHONPATH=src python scripts/22_linkedin.py   # writes results/DE_RECENT/figures/story/30_linkedin.png

Needs Google Chrome. The 2026 numbers are read from the final test, the 2025 ones are computed from the forecasts.
"""
import importlib.util
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("info", Path(__file__).with_name("19_infographic.py"))
info = importlib.util.module_from_spec(spec)
spec.loader.exec_module(info)
stage, text, badge, card, icon, add = info.stage, info.text, info.badge, info.card, info.icon, info.add
INK, MUTED, PURPLE, GRAY, SUN, BLUE = info.INK, info.MUTED, info.PURPLE, info.GRAY, info.SUN, info.BLUE
W, H, M = 1080, 1350, 60


def main():
    final = pd.read_csv(stage.RESULTS / "final_test_2026" / "scores.csv", index_col=0)["MAE"]
    won = pd.read_csv(stage.RESULTS / "final_test_2026" / "comparisons.csv", index_col=0).loc["mix beats lear"]
    _, T = stage.all_points()
    fc = info.forecasts.load_all()
    m = {n: np.abs(stage.points(fc[fc.model == f"chronos2_{n}"]) - T[2025]).mean()
         for n in ("zs_univariate", "zs_covariates", "ft_3m", "ft_12m", "ft_48m")}
    cut = 100 * (1 - m["zs_covariates"] / m["zs_univariate"])
    assert won["result"] == "yes" and final.idxmin() == "mix"
    assert min(m[k] for k in ("ft_3m", "ft_12m", "ft_48m")) > 0.99 * m["zs_covariates"]      # "no clear gain"

    add(f'<rect width="{W}" height="{H}" fill="{info.PAGE}"/>')
    text(M, 112, "Two ready-made AI models beat", 60, INK, True)
    text(M, 182, "the standard price forecast", 60, INK, True)
    text(M, 236, "Predicting tomorrow’s 24 hourly electricity prices in Germany", 31, MUTED)

    # the main result
    y = 276
    card(M, y, W - 2 * M, 570)
    badge("trophy", M + 84, y + 92, 48, PURPLE)
    text(M + 156, y + 130, f"−{won['gain %']:.0f}% error", 108, INK, True)
    text(M + 36, y + 196, "Final test on 2026, scored only once", 32, INK, True)
    text(M + 36, y + 236, "Average error, € per MWh. Lower is better.", 27, MUTED)
    rows = [("LEAR (standard model)", "lear"), ("Neural network", "dnn"), ("Chronos-2 (AI)", "chronos2"), ("TabPFN-2 (AI)", "tabpfn2"),
            ("Both AIs, averaged", "mix")]
    x0, room = M + 366, 460
    for k, (name, key) in enumerate(rows):
        cy, mine = y + 288 + 58 * k, key == "mix"
        bw = room * final[key] / final["lear"]
        text(M + 36, cy + 10, name, 29, INK, mine)
        add(f'<rect x="{x0}" y="{cy - 19}" width="{bw:.1f}" height="38" rx="5" fill="{PURPLE if mine else GRAY}"/>')
        text(x0 + bw + 14, cy + 11, f"{final[key]:.1f}", 31, INK, mine)

    # three findings
    y, gap = 870, 21
    w = (W - 2 * M - 2 * gap) / 3
    tiles = (("cloud-sun", SUN, f"−{cut:.0f}% error", ("from adding demand,", "wind and solar", "forecasts*")),
             ("graduation-cap", BLUE, "No clear gain", ("from fine-tuning", "on German prices*", "")),
             ("calendar-days", PURPLE, won["months won"].replace("/", " of "), ("months of 2026 won", "against LEAR by", "the AI average")))
    for k, (ic, c, big, lines) in enumerate(tiles):
        x = M + k * (w + gap)
        card(x, y, w, 290)
        badge(ic, x + 58, y + 58, 32, c)
        text(x + 26, y + 142, big, 38, INK, True)
        for j, s in enumerate(lines):
            text(x + 26, y + 186 + 36 * j, s, 27, MUTED)

    text(M, 1206, "*Chronos-2 on its own, tested on 2025.", 23, MUTED)
    text(M, 1238, "Wind and solar forecasts come out after the auction: real errors may be a bit higher.", 23, MUTED)
    text(M, 1270, "Data: Bundesnetzagentur | SMARD.de (CC BY 4.0). Built with PriorLabs-TabPFN. Icons: Lucide.", 21, MUTED)
    text(M, 1314, "github.com/ROUSenghak/epf-foundation-models", 28, INK, True)

    out = (stage.RESULTS / "figures" / "story" / "30_linkedin.png").resolve()
    page = (f'<!doctype html><meta charset="utf-8"><style>html,body{{margin:0}}svg{{display:block}}</style>'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
            f'font-family="Helvetica Neue, Arial, sans-serif">{"".join(info.svg)}</svg>')
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "post.html"
        f.write_text(page, encoding="utf-8")
        subprocess.run([info.CHROME, "--headless", "--disable-gpu", f"--user-data-dir={tmp}/profile", "--hide-scrollbars",
                        f"--screenshot={out}", f"--window-size={W},{H}", "--force-device-scale-factor=2", f.as_uri()],
                       check=True, capture_output=True, timeout=90)
    print("saved", out)


if __name__ == "__main__":
    main()
