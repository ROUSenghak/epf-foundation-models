"""Figure style shared by every plot, after the figures of the Chronos-2 paper (arXiv:2610.41956): charts in rounded boxes with bold letters,
centred plain titles, thin grid, framed legends, outlined bars, one colour and one marker per model everywhere. Importing it sets the style."""
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.container import BarContainer
from matplotlib.patches import FancyBboxPatch
from matplotlib.transforms import Bbox

COLOR = {"lear": "#d55e00", "chronos": "#0072b2", "tabpfn": "#009e73", "mix": "#916cb4", "dnn": "#e69f00", "naive": "#7f7f7f"}
MARKER = {"lear": "o", "chronos": "s", "tabpfn": "^", "mix": "D", "dnn": "P", "naive": "v"}
NAME = {"lear": "LEAR", "chronos": "Chronos-2", "tabpfn": "TabPFN-2", "mix": "Mix (Chronos-2 + TabPFN-2)", "dnn": "DNN", "naive": "Naive"}
HIGH, NEG, INK, MUTED, GRID = "#d1495b", "#2c6fbb", "#22303c", "#666666", "#dcdcdc"     # high events, negative events
SOURCE = "Data: Bundesnetzagentur | SMARD.de (CC BY 4.0)"
EDGE = "#5a5a5a"                                 # line of the boxes
MARGIN, GAP, PAD = 0.04, 0.09, 0.13              # inches: around the figure, between boxes, inside a box
PURPLES = LinearSegmentedColormap.from_list("purples", ["#f7f3fa", "#c9b5dc", "#916cb4", "#4b2a6b"])
DIVERGING = LinearSegmentedColormap.from_list("diverging", ["#0072b2", "#8fc1de", "#f0f0f0", "#eeb28c", "#d55e00"])     # blue low, orange high

_installed = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [f for f in ("Helvetica Neue", "Helvetica", "Arial") if f in _installed] + ["DejaVu Sans"], "font.size": 9,
    "axes.titlesize": 10.5, "axes.titleweight": "normal", "axes.titlelocation": "center", "axes.labelsize": 9, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "legend.fontsize": 8.2, "legend.frameon": True, "legend.edgecolor": "#cccccc", "legend.framealpha": 0.9, "legend.fancybox": True,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.9, "axes.edgecolor": "#111111", "axes.axisbelow": True, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "xtick.major.size": 3, "ytick.major.size": 3, "lines.linewidth": 1.5, "pdf.fonttype": 42, "svg.fonttype": "none",
    "figure.constrained_layout.use": True, "mathtext.fontset": "cm",
})


def _groups(fig, boxes):
    """Charts per box: as given, else one box per chart. A colour bar goes with its chart."""
    bars = {a: a._colorbar.mappable.axes for a in fig.axes if getattr(a, "_colorbar", None)}
    out = [list(b) for b in boxes] if boxes is not None else [[a] for a in fig.axes if a not in bars and a.get_visible()]
    for a, parent in bars.items():
        next(g for g in out if parent in g).append(a)
    return out


def _spans(lo, hi, start, end):
    """Edges that split [start, end] halfway between neighbours, given their sorted extents."""
    cut = [(h + l) / 2 for h, l in zip(hi[:-1], lo[1:])]
    return list(zip([start, *[c + GAP / 2 for c in cut]], [*[c - GAP / 2 for c in cut], end]))


def frame(fig, note: str = "", boxes=None) -> None:
    """Lay the figure out, draw the rounded boxes and letters, and add the note. boxes: lists of charts that share a box."""
    for ax in fig.axes:
        for c in ax.containers:
            if isinstance(c, BarContainer):
                for p in c:
                    p.set(edgecolor="#222222", linewidth=0.7)
    W, H = fig.get_size_inches()
    text = fig.text(MARGIN / W + 0.004, 0.05 / H, note, fontsize=7, color=MUTED, ha="left", va="bottom")
    text.set_in_layout(False)
    foot = 0.24
    side = MARGIN + PAD - 0.04
    fig.get_layout_engine().set(w_pad=PAD, h_pad=PAD, wspace=0, hspace=0, rect=(side / W, (foot + 0.03) / H, 1 - 2 * side / W, 1 - (foot + 0.03 + MARGIN + 0.02) / H))
    fig.draw_without_rendering()
    r, inch = fig.canvas.get_renderer(), fig.dpi_scale_trans.inverted()
    groups = _groups(fig, boxes)
    ext = [Bbox.union([b for a in g for b in (a.get_tightbbox(r), a.get_window_extent(r)) if b is not None]).transformed(inch) for g in groups]
    rows = []                                                                    # boxes side by side share a row
    for i in sorted(range(len(ext)), key=lambda i: -ext[i].y1):
        row = next((w for w in rows if ext[i].y1 > (min(ext[j].y0 for j in w) + max(ext[j].y1 for j in w)) / 2), None)
        rows.append([i]) if row is None else row.append(i)
    rows = [sorted(w, key=lambda i: ext[i].x0) for w in rows][::-1]
    ys = _spans([min(ext[i].y0 for i in w) for w in rows], [max(ext[i].y1 for i in w) for w in rows], foot, H - MARGIN)
    place = {}
    for w, (y0, y1) in zip(rows, ys):
        same = [v for v in rows if len(v) == len(w)]                              # equal rows share their column edges
        for i, (x0, x1) in zip(w, _spans([min(ext[j].x0 for j in c) for c in zip(*same)], [max(ext[j].x1 for j in c) for c in zip(*same)], MARGIN, W - MARGIN)):
            place[i] = (x0, y0, x1, y1)
    for i, (x0, y0, x1, y1) in place.items():
        fig.add_artist(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.14", transform=fig.dpi_scale_trans, fc="none", ec=EDGE, lw=1.1))
    if len(place) > 1:
        for letter, i in zip("abcdefghijkl", (i for w in rows[::-1] for i in w if any(a.axison for a in groups[i]))):      # a box with only a legend gets no letter
            x0, y0, x1, y1 = place[i]
            fig.text(x0 + 0.09, y1 - 0.07, letter, transform=fig.dpi_scale_trans, fontsize=12.5, fontweight="bold", ha="left", va="top", color="#111111")
    fig.set_layout_engine("none")
