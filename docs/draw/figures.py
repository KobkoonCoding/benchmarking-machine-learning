"""Draws the white charts and the moving picture from the files in results/. Style: plate.py. The dark pictures: cards.py. Usage: figures.py [name ...]"""
from __future__ import annotations

import sys

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LightSource, to_rgb
from PIL import Image
from scipy.stats import norm

import plate as P
from fiveideas import vae
from fiveideas.common import RESULTS, ROOT, load_json, stock_prices

DOCS = ROOT / "docs" / "images"
SHOWN = "stocks" if stock_prices() else "industries"
NAMES = ["T-shirts", "trousers", "pullovers", "dresses", "coats", "sandals", "shirts", "sneakers", "bags", "boots"]
WATER = LinearSegmentedColormap.from_list("blue", ["#08366C", P.OURS, "#5E93CB", P.OURS_TINT, "#F4F8FD"])
FABRIC = LinearSegmentedColormap.from_list("ink", ["#FFFFFF", P.OURS_TINT, "#5E93CB", P.OURS, "#0A1F3A"])


# ---- clothes

def tailor():
    """The decoder of the saved model: two numbers in, one picture out."""
    kept = np.load(RESULTS / "a_pictures.npz")
    model = vae.Autoencoder(784, 2, tuple(int(h) for h in kept["hidden"]))
    decoder = kept["decoder"].astype(np.float32)
    return (lambda z: np.clip(model.decoder.activations(decoder, np.asarray(z, np.float32))[-1], 0, 1).reshape(-1, 28, 28)), kept["codes"], kept["truth"]


def sheet(pictures: np.ndarray, across: int, gap: int = 2) -> np.ndarray:
    rows = [np.hstack([np.pad(p, gap) for p in pictures[i:i + across]]) for i in range(0, len(pictures), across)]
    return np.vstack(rows)


def clothes() -> None:
    make, _, _ = tailor()
    across, down = 12, 8
    line = lambda n: norm.ppf((np.arange(n) + 0.5) / n)
    z = [(x, y) for y in line(down)[::-1] for x in line(across)]
    fig = P.plate("New clothes from 2 numbers")
    ax = P.box(fig, 56, 200, 1488, 992)
    ax.imshow(sheet(make(z), across), cmap=FABRIC, vmin=0, vmax=1, interpolation="lanczos")
    P.save(fig, DOCS / "a_clothes.png")


def clothes_map() -> None:
    """Real test pictures at the place where the encoder puts them. The axes are stretched so that every place is equally likely for a new piece."""
    from fiveideas.data import pictures
    _, codes, truth = tailor()
    real = pictures("fashion", "t10k")[0].reshape(-1, 28, 28) / 255
    where = norm.cdf(codes)
    cell_x, cell_y, size = 31, 20, 48
    canvas = np.zeros((cell_y * size, cell_x * size))
    grid = np.floor(where * [cell_x, cell_y]).clip(0, [cell_x - 1, cell_y - 1]).astype(int)
    for cx in range(cell_x):
        for cy in range(cell_y):
            here = np.flatnonzero((grid[:, 0] == cx) & (grid[:, 1] == cy))
            if len(here):
                middle = (np.array([cx, cy]) + 0.5) / [cell_x, cell_y]
                best = here[np.argmin(np.sum((where[here] - middle) ** 2, axis=1))]
                top = (cell_y - 1 - cy) * size
                canvas[top:top + size, cx * size:(cx + 1) * size] = np.asarray(Image.fromarray(real[best].astype("f4")).resize((size, size), Image.LANCZOS))
    fig = P.plate("Where real clothes land")
    left, top, w, h = 56, 200, cell_x * size, cell_y * size
    P.box(fig, left, top, w, h).imshow(canvas, cmap=FABRIC, vmin=0, vmax=1, aspect="auto")
    spots = []
    for k, name in enumerate(NAMES):
        x, y = np.median(where[truth == k], axis=0)
        spots.append([np.clip(top + (1 - y) * h, top + 40, top + h - 40), np.clip(left + x * w, left + 170, left + w - 170), name])
    spots.sort()
    for a in range(1, len(spots)):                                     # names that would touch move down
        for b in range(a):
            if abs(spots[a][1] - spots[b][1]) < 290 and spots[a][0] - spots[b][0] < 78:
                spots[a][0] = spots[b][0] + 78
    for y, x, name in spots:
        P.write(fig, x, y, name, size=P.SMALLEST, color=P.INK, bold=True, ha="center", va="center", bbox={"facecolor": P.PAPER, "edgecolor": "none", "pad": 4, "alpha": 0.92})
    P.save(fig, DOCS / "a_map.png")


def walk() -> None:
    """The moving picture: a closed walk through the map of clothes. Left the map with the walker, right the piece of clothing at that place."""
    make, codes, truth = tailor()
    middles = np.array([np.median(norm.cdf(codes[truth == k]), axis=0) for k in range(10)])
    around = middles - middles.mean(axis=0)
    stops = middles[np.argsort(np.arctan2(around[:, 1], around[:, 0]))].clip(0.06, 0.94)
    frames, per = [], 12
    path = np.vstack([stops[i] + (stops[(i + 1) % 10] - stops[i]) * (0.5 - 0.5 * np.cos(np.pi * t / per)) for i in range(10) for t in range(per)])
    across, down = 14, 14
    line = lambda n: norm.ppf((np.arange(n) + 0.5) / n)
    ground = sheet(make([(x, y) for y in line(down)[::-1] for x in line(across)]), across, 1)
    now = make(norm.ppf(path))
    for k, (x, y) in enumerate(path):
        fig = P.plate("A walk through new clothes")
        ax = P.box(fig, 56, 230, 850, 850)
        ax.imshow(ground, cmap=FABRIC, vmin=0, vmax=1.6, extent=(0, 1, 0, 1), aspect="auto", interpolation="lanczos")
        trail = path[max(0, k - 10):k + 1]
        ax.plot(trail[:, 0], trail[:, 1], color=P.CONTRAST, lw=9, solid_capstyle="round")
        ax.plot(x, y, "o", ms=36, color=P.CONTRAST, mec=P.PAPER, mew=5, clip_on=False)
        P.box(fig, 950, 330, 600, 600).imshow(now[k], cmap=FABRIC, vmin=0, vmax=1, interpolation="lanczos")
        z = norm.ppf([x, y])
        P.write(fig, 1250, 1000, f"{round(z[0], 1) + 0.0:+.1f}   {round(z[1], 1) + 0.0:+.1f}".replace("-", "\u2212"), size=80, color=P.CONTRAST, bold=True, ha="center")
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).resize((800, 600), Image.LANCZOS))
        P.plt.close(fig)
    ramp = lambda a, b, n: [tuple(int(round(255 * ((1 - t) * p + t * q))) for p, q in zip(to_rgb(a), to_rgb(b))) for t in np.linspace(0, 1, n)]
    colors = [tuple(int(round(255 * v)) for v in FABRIC(t)[:3]) for t in np.linspace(0, 1, 200)] + ramp(P.CONTRAST, P.PAPER, 24) + ramp(P.INK, P.PAPER, 24)
    palette = Image.new("P", (1, 1))
    palette.putpalette([v for c in colors for v in c] + [255] * (768 - 3 * len(colors)))
    small = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    small[0].save(DOCS / "walk.gif", save_all=True, append_images=small[1:], duration=90, loop=0, optimize=True)


# ---- labels

def curve_axes(fig, x, y, w, h):
    ax = P.box(fig, x, y, w, h)
    ax.axhline(0, color=P.INK, lw=3, clip_on=False)
    return ax


def labels() -> None:
    b = load_json("b")["sets"]
    fig = P.plate("What unlabelled pictures buy")
    n = [10, 20, 50, 100, 200, 500]
    for k, (which, name) in enumerate((("digits", "digits"), ("fashion", "clothes"), ("cifar", "photos"))):
        s = b[which]
        x0, w = 64 + k * 510, 440
        ax = curve_axes(fig, x0, 350, w, 560)
        ax.axhline(1, color=P.INK, lw=2, dashes=(4, 4))
        if k == 0:
            P.write(fig, x0, 283, "100% right", size=P.SMALLEST)
        both = np.array([s["accuracy"]["spreading"][str(i)][0] for i in n])
        alone = np.array([s["accuracy"][s["best_labels_only"][str(i)]][str(i)][0] for i in n])
        t = np.log(n)
        ax.fill_between(t, both, alone, where=both >= alone, interpolate=True, color=P.OURS_TINT, lw=0)
        ax.fill_between(t, both, alone, where=both <= alone, interpolate=True, color=P.CONTRAST_TINT, lw=0)
        ax.plot(t, alone, color=P.INK, lw=5, clip_on=False)
        ax.plot(t, both, color=P.OURS, lw=9, clip_on=False, solid_capstyle="round")
        ax.set_xlim(t[0], t[-1])
        ax.set_ylim(0, 1)
        P.write(fig, x0, 250, name, bold=True, va="baseline")
        for i in (10, 50, 500):
            P.write(fig, x0 + w * (np.log(i) - t[0]) / (t[-1] - t[0]), 925, str(i), size=P.SMALLEST, ha={10: "left", 50: "center", 500: "right"}[i])
    P.write(fig, 64, 1015, "labels", size=P.SMALLEST)
    P.write(fig, 530, 1015, "Blue: with unlabelled pictures", bold=True, color=P.OURS)
    P.write(fig, 530, 1095, "Black: labels only", bold=True)
    P.save(fig, DOCS / "b_labels.png")


# ---- spring

def spring() -> None:
    c = load_json("c_picture")
    t, stop = np.array(c["times"]) / c["period"], 4
    fig = P.plate("Forecast where data stop")
    ax = P.box(fig, 64, 300, 1472, 590)
    ax.axvspan(stop, 8, color=P.OURS_TINT, lw=0)
    ax.plot(t, c["truth"], color=P.INK, lw=5)
    ax.plot(t, np.clip(c["plain"], -1.6, 1.6), color=P.CONTRAST, lw=6)
    ax.plot(t, c["taught"], color=P.OURS, lw=9, dashes=(2.2, 1.1))
    ax.plot(np.array(c["readings"][0]) / c["period"], c["readings"][1], "o", ms=17, color=P.INK, mec=P.PAPER, mew=2)
    ax.set_xlim(0, 8)
    ax.set_ylim(-1.25, 1.25)
    P.write(fig, 64, 255, "measurements", bold=True, va="baseline")
    P.write(fig, 830, 255, "forecast", bold=True, va="baseline")
    P.write(fig, 64, 920, "Black: the true motion", bold=True)
    P.write(fig, 64, 1005, "Blue: network with the equation", bold=True, color=P.OURS)
    P.write(fig, 64, 1090, "Orange: network without it", bold=True, color=P.CONTRAST)
    P.save(fig, DOCS / "c_spring.png")


# ---- surface

def surface() -> None:
    s = np.load(RESULTS / "d_surface.npz")
    X, Y = np.meshgrid(s["xs"], s["ys"])
    Z = np.log10(s["z"])
    fig = P.plate("Down the loss surface")
    ax = fig.add_axes((-0.05, -0.13, 1.1, 1.0), projection="3d", computed_zorder=False, facecolor="none")
    ax.set_axis_off()
    level = (Z - Z.min()) / (Z.max() - Z.min())
    turn = 180 if s["path"][0, 0] > 0 else 0                       # look from behind the valley towards the start
    colors = LightSource(turn - 70, 38).shade(level**0.8, WATER, blend_mode="soft", vert_exag=30)
    ax.plot_surface(X, Y, Z, facecolors=colors, rcount=101, ccount=101, lw=0, antialiased=False, shade=False, zorder=1)
    for k in range(0, 101, 5):
        ax.plot(X[k], Y[k], Z[k] + 0.01, color=P.PAPER, lw=1.6, alpha=0.75, zorder=2)
        ax.plot(X[:, k], Y[:, k], Z[:, k] + 0.01, color=P.PAPER, lw=1.6, alpha=0.75, zorder=2)
    height = np.log10(s["drawn_loss"]) + 0.06
    for color, width, order in ((P.PAPER, 17, 3), (P.CONTRAST, 10, 4)):
        ax.plot(*s["path"].T, height, color=color, lw=width, zorder=order, solid_capstyle="round")
    for i in (0, len(height) - 1):
        ax.plot(*s["path"][i:i + 1].T, height[i:i + 1], "o", ms=30, color=P.CONTRAST, mec=P.PAPER, mew=5, zorder=5)
    ax.view_init(38, turn + 14)
    ax.set_box_aspect((1.25, 1, 0.55), zoom=1.12)
    P.write(fig, 64, 190, "Orange: the real path of the training", size=P.SMALLEST, color=P.CONTRAST, bold=True)
    P.save(fig, DOCS / "d_surface.png")


# ---- money

def money() -> None:
    m = np.load(RESULTS / "e_money.npz")
    fig = P.plate("Tomorrow's market")
    left, top, w, h = 64, 260, 900, 760
    curves = {k: np.cumprod(1 + m[f"{SHOWN}_{k}"]) for k in ("buy_and_hold", "up_net", "best_net")}
    high = max(c.max() for c in curves.values()) * 1.03
    ax = P.box(fig, left, top, w, h)
    ax.axhline(0, color=P.INK, lw=3)
    ends = []
    for key, words, color, width in (("buy_and_hold", "buy and hold", P.INK, 8), ("up_net", "our forecasts", P.OURS, 8), ("best_net", "surest fifth", P.CONTRAST, 6)):
        ax.plot(curves[key], color=color, lw=width, solid_joinstyle="round")
        ends.append([top + h * (1 - curves[key][-1] / high), curves[key][-1], words, color])
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 150)
    for y, value, words, color in ends:
        P.write(fig, left + w + 40, y, f"${value:.2f}", size=80, bold=True, color=color, va="center")
        P.write(fig, left + w + 40, y + 65, words, size=P.SMALLEST, bold=color == P.CONTRAST, color=color, va="center")
    ax.set_xlim(0, len(curves["up_net"]) - 1)
    ax.set_ylim(0, high)
    P.write(fig, left, 1040, "2013", size=P.SMALLEST)
    P.write(fig, left + w, 1040, "2023", size=P.SMALLEST, ha="right")
    P.write(fig, left, 1110, "One dollar, trading costs paid", size=P.SMALLEST)
    P.save(fig, DOCS / "e_money.png")


DRAWINGS = {"clothes": clothes, "map": clothes_map, "walk": walk, "labels": labels, "spring": spring, "surface": surface, "money": money}

if __name__ == "__main__":
    for name in sys.argv[1:] or DRAWINGS:
        DRAWINGS[name]()
        print("drawn:", name, flush=True)
