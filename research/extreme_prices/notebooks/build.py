"""Writes and runs the four notebooks. Text and code live here so that the notebooks can always be rebuilt.

    PYTHONPATH=src:research/extreme_prices/src .venv/bin/python research/extreme_prices/notebooks/build.py [1 2 3 4]
"""
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
SETUP = '''import sys, warnings
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "research/extreme_prices/src")]
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from IPython.display import Image, display
from extreme import evaluate as ev, evt, events, stats, battery
from extreme.paths import METRICS, TABLES, PRED
from extreme.setup import EVAL, VAL, best_detector, direct_scores, event, forecast, market, positions, selected
show = lambda n: display(Image(ROOT / f"research/extreme_prices/results/figures/{n}.png", width=950))
md, pos = market(), positions(EVAL)
print(len(md.days), "days,", md.days[0].date(), "to", md.days[-1].date(), "| 2026:", len(pos), "days")'''
HEAD = ["Question", "Motivation", "Maths", "Data and assumptions", "Method", "Implementation", "Results", "Interpretation", "Limitations", "Conclusion"]
BOOKS = {}

BOOKS[1] = ("01_events_and_conditions", "When do extreme prices happen?", [
"How often do German day-ahead prices become extreme, do extremes come in groups, and what does the market look like when they do? (RQ1, RQ2)",
"An event that is rare, random and unrelated to anything visible could not be forecast. So before training a model, we look for structure: memory, a daily rhythm, and a link to demand, wind and sun.",
r"""The limit for a high price moves with the market. With $u_d$ = 99% quantile of the 90 days before day $d$:

$$Y^{high}_{d,h}=1\{P_{d,h}>u_d\},\qquad Y^{neg}_{d,h}=1\{P_{d,h}<0\}$$

**Extremal index** $\theta$: roughly one divided by the mean length of a cluster. $\theta=1$ means that extremes come alone.""",
"Hourly prices from SMARD, October 2018 to December 2026. The limit for day $d$ uses only earlier days. Nothing is removed: outliers are the topic. Hourly prices are averages of four quarter-hours since October 2025, which flattens peaks.",
"1. Mark every extreme hour. 2. Join consecutive hours into episodes. 3. Compare the chance of an event after an event day with the chance if the same days were shuffled. 4. Compare demand, wind and sun in extreme and in other hours.",
[("code", '''P = md.price
y, u, _ = event("high")
d = md.pos("2025-01-20")
print("limit for 20 January 2025:", round(u[d], 1))
print("by hand, from the 90 days before:", round(np.quantile(P[d-90:d], 0.99), 1))
print("extreme hours that day:", np.flatnonzero(y[d]), "with prices", P[d][y[d] == 1])''')],
[("code", 'show("01_price_history")'), ("code", 'pd.read_csv(TABLES / "events_by_year.csv").query("event != \'high200\'").set_index(["event", "year"])'),
 ("code", 'show("05_episodes_and_clustering")'), ("code", 'pd.read_csv(TABLES / "clustering.csv").set_index("event").T'), ("code", 'show("03_calendar")'), ("code", 'show("06_residual_demand")'),
 ("code", 'pd.read_csv(TABLES / "event_rate_by_residual_decile.csv").set_index("decile").T')],
"""- **Extremes have memory.** After a day with a high price, the next day also has one in 45% of cases. If days were shuffled it would be 15%.
- **They have a rhythm.** High prices sit in the evening, negative ones around midday in spring and summer.
- **They sit at the two ends of residual demand** (demand minus wind and sun). All high hours lie in the top three tenths, almost all negative hours in the lowest two.
- **But residual demand is not enough.** Even in the top tenth, only 11% of the hours are extreme. Something else decides which ones.""",
"This describes association, not causes. Outages, fuel prices and neighbouring countries are missing. The rolling limit means *unusual*, not *expensive*: after a long expensive period, a high price stops counting as high.",
"Extremes are clustered and tied to visible conditions, so there is something to predict. The hard part is the high side: many tight evenings stay harmless."])

BOOKS[2] = ("02_extreme_value_theory", "Does extreme value theory help?", [
"Can the theory of extremes give better probabilities for rare prices than simply counting past forecast errors? (RQ5)",
"Rare events leave few examples. Extreme value theory promises a formula for the tail, so that we can say something about levels that were never, or hardly ever, seen.",
r"""Above a high level $v$, excesses follow approximately a **generalised Pareto distribution**:

$$\Pr(X-v>x\mid X>v)=\left(1+\xi x/\sigma\right)^{-1/\xi}$$

$\xi>0$ heavy tail, $\xi=0$ exponential, $\xi<0$ bounded. Three things must not be mixed up: the *probability* of an event $\Pr(P>u)$, the *size* given an event $E[P-u\mid P>u]$, and their product.

For tomorrow we need a tail that moves with the forecast. With $Z=(P-\hat P)/s$ and $s$ from the 80% range:

$$\Pr(P>u\mid \text{today})=\Pr\left(Z>\frac{u-\hat P}{s}\right)$$""",
"Forecast errors of the mix (average of Chronos-2 and TabPFN-2) from January 2024. The mix uses the wind and solar forecast that is published after the auction, so this is a retrospective test. Assumption: after dividing by the range, all hours share one tail.",
"Three tails on the same errors: normal, empirical (counting) and Pareto beyond the 95% quantile. All three share centre and scale. Re-fitted every month on past days. Judged by log loss on all hours, and by counting how often real prices exceed the predicted quantiles.",
[("code", '''mix, q = forecast("mix")
s = np.maximum(q[..., 8] - q[..., 0], 2) / evt.Z80
past = positions(("2024-01-01", "2025-12-31"))
z = ((md.price - mix) / s)[past].ravel()
v = np.quantile(z, 0.95)
xi, sigma = evt.fit_gpd(z[z > v] - v)
print(f"95% quantile of the standardised error: {v:.2f}; shape xi = {xi:.2f}, scale = {sigma:.2f}")
for tail in ("normal", "empirical", "gpd"):
    t = evt.ResidualTail(z, tail)
    print(f"{tail:10s} P(Z > 3) = {t.sf(np.array([3.0]))[0]:.4f}   P(Z > 8) = {t.sf(np.array([8.0]))[0]:.6f}")''')],
[("code", 'show("07_evt_diagnostics")'), ("code", '''t = pd.read_csv(METRICS / "evt_probabilities_evaluation.csv")
t[t.scale == "width"].pivot(index="event", columns="tail", values="log_loss").loc[["high", "high200", "high300", "neg"], ["normal", "empirical", "gpd"]]'''),
 ("markdown", "How many hours of 2026 lay above the predicted quantile? The last row is the number a perfect model would give on average."),
 ("code", 'pd.read_csv(METRICS / "evt_tail_counts_evaluation.csv").rename(columns={"Unnamed: 0": "scale", "Unnamed: 1": "tail"}).set_index(["scale", "tail"]).round(1)'),
 ("code", 'pd.read_csv(TABLES / "evt_by_year.csv").set_index("year")')],
"""- **Pareto and counting give the same probabilities.** With two years of hourly errors, the limit for a high price almost always lies where past errors exist, so no formula is needed.
- **The normal tail is clearly wrong.** At the 99.9% level it was exceeded 61 times instead of 9.
- **The scale matters more than the tail.** Dividing by the forecast range lowers the log loss for high prices from 0.047 to 0.033. The choice of tail changes it by 0.0002.
- **The tail of raw prices is not stable.** Its shape changes from bounded (2022) to heavy (2024). A return level computed from it says little about next year.""",
"The Pareto tail could still pay off for much rarer levels or with a shorter history. For negative prices, the price floor cuts the tail off. The same shape is assumed for all hours.",
"Tail theory describes past errors well but adds nothing measurable for tomorrow's alarm. The useful ingredient is the width of the forecast range."])
