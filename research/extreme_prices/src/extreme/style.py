"""The figures of this study in the shared style of the project (src/epf/figstyle.py)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from epf.figstyle import COLOR, EDGE, GRID, HIGH, INK, MARKER, MUTED, NAME, NEG, SOURCE, frame     # noqa: F401 (used by the figure scripts)

from .paths import FIGS


def save(fig, name: str, note: str = "", boxes=None) -> None:
    """Draw the boxes and letters, add the note and the source, and write PNG and PDF. boxes: lists of charts that share a box."""
    FIGS.mkdir(parents=True, exist_ok=True)
    frame(fig, (note + "  " if note else "") + SOURCE, boxes)
    fig.savefig(FIGS / f"{name}.png", dpi=220)
    fig.savefig(FIGS / f"{name}.pdf")
    plt.close(fig)
