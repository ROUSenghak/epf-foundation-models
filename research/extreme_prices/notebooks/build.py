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

BOOKS[3] = ("03_detecting_extremes", "Can we raise an alarm the day before?", [
"Does a trained classifier find extreme hours better than a simple check of a good price forecast? Do uncertainty and disagreement help? And how much depends on information that arrives after the auction? (RQ3, RQ4, RQ7)",
"A classifier costs work: features, training, monthly re-fits. The honest opponent is free: take the price forecast and look how close it comes to the limit.",
r"""**Direct scores** from a forecast $\hat P$ with quantiles $\hat q$, limit $u$ and 90-day median $m$:

$$\hat P-u,\qquad \frac{\hat P-u}{u-m},\qquad \frac{\hat q_{.5}-u}{\hat q_{.9}-\hat q_{.5}}$$

**Average precision** adds up precision over all steps of recall: $AP=\sum_n (R_n-R_{n-1})\,P_n$. Guessing gives the share of extreme hours. **Log loss** and **Brier score** judge the probabilities themselves.""",
"Three information settings. *Retrospective*: with the wind and solar forecast published after the auction. *Strict*: without it. *Strict + weather*: with our own wind and solar forecast from archived weather runs at least 48 hours old. 2026 was not used to choose models, but it is not an untouched test year.",
"Logistic regression, random forest and boosted trees, re-fitted monthly on past days. Model, settings, baseline and alarm cut-off were chosen on July 2024 – December 2025. Differences: 95% intervals from resampling blocks of 7 days, Holm correction over eight planned tests.",
[("code", '''S = selected()
print("chosen classifier:", S["classifier"]["high"]["B"])
print("chosen direct score:", S["baseline"]["high"]["B"])
y = event("high")[0]
clf = best_detector("high", first=EVAL[0], last=EVAL[1])[pos]
direct = direct_scores("high")[S["baseline"]["high"]["B"]][pos]
print("AP classifier %.3f, direct %.3f, guessing %.3f" % (ev.ap(y[pos].ravel(), clf.ravel()), ev.ap(y[pos].ravel(), direct.ravel()), y[pos].mean()))
r = stats.paired_bootstrap(ev.ap, y[pos], clf, direct, B=200)
print("difference %.3f, 95%% interval [%.3f, %.3f] (200 draws here, 1,000 in the study)" % (r["diff"], r["low"], r["high"]))''')],
[("code", 'show("09_precision_recall")'), ("code", 'pd.read_csv(METRICS / "hypothesis_tests.csv")[["id", "comparison", "A", "B", "diff", "low", "high", "p_holm", "supported"]].round(3)'), ("code", 'show("12_hypothesis_tests")'),
 ("markdown", "**What does the late forecast buy?** The same model with three sets of information:"), ("code", 'show("20_information_timing")'),
 ("markdown", "**Which inputs matter?** One group of inputs at a time, and combinations:"), ("code", 'show("11_ablation")'), ("code", 'show("10_calibration")'), ("code", 'show("17_case_studies")')],
"""- **No clear winner.** For high prices the classifier is ahead by 0.06, but the interval runs from −0.09 to 0.21. For negative prices there is no useful gain.
- **Uncertainty and disagreement do not improve the ranking** once the point forecasts are known. For negative prices they may improve the probabilities a little (log loss 0.057 to 0.052, a secondary result).
- **Information helped more than refinement.** Going from strict inputs to archived weather raises AP for high prices from 0.40 to 0.62. None of the refinements tested came near that.
- **Alarms are possible in time, but noisy.** With weather data the alarm caught 50 of 52 high-price days; 59 other alarm days had no high hour.
- **Some spikes stay invisible.** On 20 January 2025 the selected classifier gave 1.3%, and only 1 of 37 scores crossed its alarm limit. Demand was high and there was little wind and sun. But since 2023, 41 earlier hours had been about as tight, and 36 of them stayed below their limit.""",
"Only 52 high-price days in 2026, so differences below about 0.12 cannot be seen. The alarm cut-off drifted: 24 false hours per 30 days instead of 10. TabPFN-2 has no strict version.",
"Start with a good price forecast and read the alarm from it. Spend effort on inputs that arrive before the auction, not on a more complex detector."])

BOOKS[4] = ("04_regimes_failures_value", "Better forecasts, warnings of failure, and money", [
"Can event probabilities improve the price forecast itself? Can we tell when the forecast will fail badly? And does a battery owner notice any of it? (RQ6, RQ8, forecast failure)",
"The mix underestimates high prices by about 100 €/MWh on average in those hours. Knowing the regime should allow a correction. And even if it does not, a warning before a bad forecast has value.",
r"""**Soft regime mixture:** one correction $g_k$ per regime (negative, normal, high), weighted by its predicted probability:

$$\hat P^{soft}=\hat P+s\sum_k\pi_k\,g_k(x)$$

**Risk and coverage:** drop the share $1-c$ of hours with the highest doubt and measure the error of the rest.""",
"The mix and all probabilities use the late wind and solar forecast (retrospective). The battery is a simulation: 1 MW, 2 MWh, 90% efficiency, one cycle a day, 5 €/MWh wear. It does not move prices.",
"Ridge regressions per regime, compared with one correction without regimes and with an oracle that knows the regime. Failure = error above the 95% quantile of the last 90 days. The battery schedule is optimised on the forecast and paid at the real price.",
[("code", '''d = md.pos("2026-06-24")
mix = forecast("mix")[0]
for name, f in (("mix", mix[d]), ("perfect foresight", md.price[d])):
    s = battery.schedule(f)
    print(f"{name:18s} buys at {np.flatnonzero(s < -0.01)}, sells at {np.flatnonzero(s > 0.01)}, earns {s @ md.price[d] - 5 * np.clip(s, 0, None).sum():.0f} EUR")''')],
[("code", 'show("13_regime_forecasts")'), ("code", 'pd.read_csv(METRICS / "regimes_evaluation.csv").set_index("model").round(2)'), ("code", 'show("08_uncertainty_and_disagreement")'), ("code", 'show("14_risk_coverage")'),
 ("code", 'pd.read_csv(METRICS / "failures_evaluation.csv").set_index("score").round(3)'), ("code", 'show("15_battery")'), ("code", 'pd.read_csv(METRICS / "alert_value_evaluation.csv").round(2)')],
"""- **Regimes trade one error for another.** High hours improve by 30%, the other 98% get worse. The total does not improve.
- **A correction without regimes had the lowest error** (13.29 against 13.74). It was not a planned test, so it is an idea for 2027, not a finding.
- **The width of the forecast range is the best warning.** Dropping the 20% most doubtful hours cuts the error from 13.7 to about 9.8. A trained failure classifier does not beat it.
- **The battery hardly cares.** It needs the cheapest and the dearest hours, not their exact price. The mix already reaches 97.6% of perfect foresight.
- **Probabilities pay off when protection is cheap.** At 5% of the avoided loss they are worth about twice as much as asking whether the forecast crosses the limit. At 50% or more, this advantage is gone for high prices.""",
"Errors on extreme hours alone reward exaggeration and are shown for description only. One small battery, no fees, no intraday trading. The euro amounts were never earned.",
"Use the width of the range as the warning light, and probabilities instead of yes/no alarms. Do not expect a battery that shifts energy within a day to pay for spike detection."])


def build(k):
    name, title, parts = BOOKS[k]
    nb = nbf.v4.new_notebook(metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    nb.cells = [md(f"# {title}\n\n*Part {k} of 4. The results come from saved forecasts; nothing large is trained here.*"), code(SETUP)]
    for i, (h, p) in enumerate(zip(HEAD, parts), 1):
        if isinstance(p, str):
            nb.cells.append(md(f"## {i}. {h}\n\n{p}"))
        else:
            nb.cells.append(md(f"## {i}. {h}"))
            nb.cells += [(md if t == "markdown" else code)(c) for t, c in p]
    NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
    nbf.write(nb, HERE / f"{name}.ipynb")
    print(name, "done", flush=True)


if __name__ == "__main__":
    for k in [int(a) for a in sys.argv[1:]] or BOOKS:
        build(k)
