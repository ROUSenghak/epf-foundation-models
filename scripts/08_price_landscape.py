"""Step 8 (CPU): rotating 3D "price landscape": typical price by hour of the day and wind + solar forecast.

    python scripts/08_price_landscape.py            # GIF, MP4 (if ffmpeg is installed) and a still PNG
    python scripts/08_price_landscape.py --still    # only the PNG
"""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource, LinearSegmentedColormap, Normalize
from PIL import Image

from epf import config, data

INK, MUTED, FAINT = "#191919", "#666666", "#d9d9d9"
BLUES = LinearSegmentedColormap.from_list("blues", ["#8fc0f5", "#6aabf1", "#3d92ee", "#2370cd", "#0f4a96", "#0a2c5c"])
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 12})

MIN_HOURS = 30      # leave a point blank unless at least this many real hours lie close to it


def landscape(hour: np.ndarray, res: np.ndarray, price: np.ndarray):
    """Locally weighted median price on an (hour, GW) grid. Neighbours: about 1 hour and 3 GW away."""
    gh, gr = np.linspace(0, 23, 70), np.linspace(0, 66, 80)
    order = np.argsort(price)
    h, r, p = hour[order], res[order], price[order]
    z = np.full((len(gr), len(gh)), np.nan)
    for j, x in enumerate(gh):
        dh = np.abs(h - x)
        wh = np.exp(-0.5 * (np.minimum(dh, 24 - dh) / 1.0) ** 2)           # 23:00 and 00:00 are neighbours
        for i, y in enumerate(gr):
            near = (np.minimum(dh, 24 - dh) <= 1) & (np.abs(r - y) <= 3)
            if near.sum() < MIN_HOURS:
                continue
            c = np.cumsum(wh * np.exp(-0.5 * ((r - y) / 3.0) ** 2))
            z[i, j] = p[np.searchsorted(c, c[-1] / 2)]
    return *np.meshgrid(gh, gr), z


def draw(grid, year: str, azim: float):
    x, y, z = grid
    fig = plt.figure(figsize=(9, 9), dpi=100, facecolor="white")
    ax = fig.add_axes([0.02, 0.03, 0.92, 0.90], projection="3d", computed_zorder=False)
    # colour = price; soft light from the left shows the shape
    filled = np.where(np.isnan(z), np.nanmedian(z), z)
    rgb = LightSource(azdeg=300, altdeg=50).shade(filled, cmap=BLUES, norm=Normalize(0, np.nanmax(z)), blend_mode="soft",
                                                  vert_exag=0.06, dx=1, dy=1)
    # the EUR 0 level, as a floor to judge height against
    ax.plot([0, 23, 23, 0, 0], [0, 0, 66, 66, 0], 0, color=FAINT, lw=1, zorder=0)
    ax.plot_surface(x, y, z, facecolors=rgb, rcount=80, ccount=70, linewidth=0, antialiased=False, shade=False, zorder=1)
    for hr, gw, text in ((18.5, 6, "Evening peak"), (12.5, 53, "Sunny midday: about €0")):
        i, j = np.abs(y[:, 0] - gw).argmin(), np.abs(x[0] - hr).argmin()
        height = np.nanmax(z[:, j]) + 24 if gw < 30 else z[i, j] + 9     # above the summit / just over the valley floor
        ax.text(hr, gw, height, text, color=INK, fontsize=12.5, fontweight="bold", ha="center", zorder=10)
    ax.view_init(elev=28, azim=azim)
    ax.set_box_aspect((1.25, 1.1, 0.85), zoom=0.98)
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_visible(False)
        axis.line.set_color(FAINT)
        axis.set_tick_params(colors=MUTED, pad=4)
    ax.set_xticks([0, 6, 12, 18, 23], ["00:00", "06:00", "12:00", "18:00", ""])
    ax.set_yticks([0, 20, 40, 60])
    ax.set_zticks([0, 50, 100, 150])
    ax.set(xlim=(0, 23), ylim=(66, 0), zlim=(min(-10, np.nanmin(z)), np.nanmax(z) * 1.02))
    ax.set_xlabel("Hour of the day", color=MUTED, labelpad=14)
    ax.set_ylabel("Wind + solar forecast (GW)", color=MUTED, labelpad=12)
    ax.set_zlabel("Typical price (€/MWh)", color=MUTED, labelpad=8)
    fig.text(0.05, 0.955, "The electricity price landscape", fontsize=20, fontweight="bold", color=INK, va="center")
    fig.text(0.05, 0.918, f"Germany, {year}. When wind and sun are strong, prices fall into the valley.",
             fontsize=12.5, color=MUTED, va="center")
    fig.text(0.05, 0.025, "Data: Bundesnetzagentur | SMARD.de (CC BY 4.0). Day-ahead prices. Rare combinations are left blank.",
             fontsize=9, color=MUTED, va="center")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--market", default="DE_RECENT")
    parser.add_argument("--still", action="store_true", help="only write the PNG")
    parser.add_argument("--frames", type=int, default=40, help="frames for one sweep; the way back reuses them")
    args = parser.parse_args()
    config.use_market(args.market)
    year = config.TEST_START[:4]
    d = data.download_market(config.MARKET).loc[year]
    grid = landscape(d.index.hour.to_numpy(), d["res_fc"].to_numpy() / 1000, d["price"].to_numpy())
    out = config.FIG_DIR / "story"
    out.mkdir(parents=True, exist_ok=True)

    fig = draw(grid, year, azim=-52)
    fig.savefig(out / "8_price_landscape.png", dpi=160)
    plt.close(fig)
    print(f"Saved {out / '8_price_landscape.png'}")
    z = grid[2]
    print(f"height range {np.nanmin(z):.0f} to {np.nanmax(z):.0f} EUR/MWh, {np.isnan(z).mean() * 100:.0f}% of the grid blank")
    if args.still:
        return

    # swing from one side to the other and back, easing at the ends: labels stay readable and the loop is seamless
    t = np.linspace(0, np.pi, args.frames)
    with tempfile.TemporaryDirectory() as tmp:
        frames = []
        for i, a in enumerate(-48 - 24 * np.cos(t)):
            fig = draw(grid, year, azim=a)
            fig.savefig(Path(tmp) / f"{i:03d}.png")
            plt.close(fig)
            frames.append(Image.open(Path(tmp) / f"{i:03d}.png").convert("RGB"))
        loop = frames + frames[-2:0:-1]
        palette = frames[len(frames) // 2].quantize(128)                    # one shared palette: no colour flicker
        gif = [f.resize((720, 720), Image.LANCZOS).quantize(palette=palette, dither=Image.Dither.NONE) for f in loop]
        gif[0].save(out / "8_price_landscape.gif", save_all=True, append_images=gif[1:], duration=90, loop=0, optimize=True)
        print(f"Saved {out / '8_price_landscape.gif'}")
        if shutil.which("ffmpeg"):
            for i, f in enumerate(loop * 2):
                f.save(Path(tmp) / f"loop_{i:03d}.png")
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "12", "-i", f"{tmp}/loop_%03d.png",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out / "8_price_landscape.mp4")], check=True)
            print(f"Saved {out / '8_price_landscape.mp4'}")
        else:
            print("ffmpeg not found: no MP4 written")


if __name__ == "__main__":
    main()
