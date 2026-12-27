"""Figure style shared by every plot: white, thin lines, one colour per model everywhere."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .paths import FIGS

COLOR = {"lear": "#d55e00", "chronos": "#3b8fd0", "tabpfn": "#009e73", "mix": "#916cb4", "dnn": "#a87b00", "naive": "#7f7f7f"}
NAME = {"lear": "LEAR", "chronos": "Chronos-2", "tabpfn": "TabPFN-2", "mix": "Mix (Chronos-2 + TabPFN-2)", "dnn": "DNN", "naive": "Naive"}
HIGH, NEG, INK, MUTED, GRID = "#d1495b", "#2c6fbb", "#222222", "#666666", "#e6e6e6"     # high events, negative events
SOURCE = "Data: Bundesnetzagentur | SMARD.de (CC BY 4.0)"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 9, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "axes.edgecolor": "#555555", "axes.axisbelow": True, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.major.size": 3, "ytick.major.size": 3, "lines.linewidth": 1.4, "pdf.fonttype": 42, "svg.fonttype": "none",
    "figure.constrained_layout.use": True, "mathtext.fontset": "cm",
})


def save(fig, name: str, note: str = "") -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.supxlabel((note + "  " if note else "") + SOURCE, fontsize=7, color=MUTED, x=0.01, ha="left")
    fig.savefig(FIGS / f"{name}.png", dpi=220)
    fig.savefig(FIGS / f"{name}.pdf")
    plt.close(fig)
