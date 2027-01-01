"""The dark pictures of the front page: main.png and one card for each method.

    python docs/draw/cards.py [main 1 2 3 4 5]

A card is a small web page, cards/card-N.html. Numbers are filled in from results/ (render.py), equations between <tex> and </tex> become
MathML by pandoc, the pictures on it are drawn here from saved results, and Chrome takes the photograph. Needs pandoc and Chrome or Chromium
(set CHROME to its path if it is not found). Stops if words run over the margin, letters are too small for a phone, or a card is too long.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageChops
from PIL.PngImagePlugin import PngInfo
from scipy.stats import norm

from fiveideas import labels, ppca, vae
from fiveideas.common import RESULTS, ROOT, load_json
from fiveideas.data import pictures
from render import SHOWN, fill, names

HERE = Path(__file__).parent / "cards"
MADE, IMAGES = HERE / "made", ROOT / "docs" / "images"
GROUND, INK, OURS, WRONG = "#0B0C0E", "#F4F6F8", "#5AA7FF", "#FF7A45"
WIDTH, MARGIN, LONGEST, SMALLEST = 1200, 56, 2700, 38
TURN, RISE = 14, 34                     # view of the loss surface, degrees


# ---- pictures on the cards

def rgb(color: str) -> np.ndarray:
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], float)


def tinted(grey: np.ndarray, color: str) -> np.ndarray:
    """Grey levels 0 to 1 as steps from the ground to one colour."""
    return (rgb(GROUND) + np.clip(grey, 0, 1)[..., None] * (rgb(color) - rgb(GROUND))).round().astype("u1")


def tiles(pieces: np.ndarray, across: int, color: str, name: str, side: int = 116) -> None:
    rows = [np.hstack([np.pad(p.reshape(28, 28), 1) for p in pieces[i:i + across]]) for i in range(0, len(pieces), across)]
    sheet = Image.fromarray(tinted(np.vstack(rows), color))
    sheet.resize((sheet.width * side // 30, sheet.height * side // 30), Image.LANCZOS).save(MADE / f"{name}.png")


def drawing(width: float, height: float, xlim, ylim):
    """Bare axes that fill a sheet of width x height card pixels."""
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=200, facecolor=GROUND)
    ax = fig.add_axes((0, 0, 1, 1), facecolor=GROUND)
    ax.set_axis_off()
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    return fig, ax


def keep(fig, name: str) -> None:
    fig.savefig(MADE / f"{name}.png", facecolor=GROUND)
    plt.close(fig)


def decoder():
    kept = np.load(RESULTS / "a_pictures.npz")
    model = vae.Autoencoder(784, 2, tuple(int(h) for h in kept["hidden"]))
    return (lambda z: np.clip(model.decoder.activations(kept["decoder"].astype(np.float32), np.asarray(z, np.float32))[-1], 0, 1)), kept


def clothes() -> None:
    """The first nine test pictures: as they are, from two straight numbers, and from our two numbers."""
    draw, kept = decoder()
    real = pictures("fashion", "t10k")[0][:9] / 256
    straight = ppca.spectrum(vae.dequantise(pictures("fashion")[0], np.random.default_rng(0)))
    for name, pieces, color in (("true", real, INK), ("straight", ppca.rebuild(straight, 2, real), WRONG), ("curved", draw(kept["codes"][:9]), OURS)):
        tiles(pieces, 3, color, f"clothes_{name}")


def fifty_labels() -> None:
    """One draw of 50 labels: the draw whose two error rates lie closest to the averages of all 100."""
    from sklearn.datasets import load_digits
    from sklearn.manifold import TSNE
    chosen = load_json("b", ROOT / "study" / "settings")
    rates = np.array([[r["right"]["spreading"], r["right"]["kernel"]] for r in load_json("b_draws") if r["set"] == "digits" and r["n"] == 50])
    draw = int(np.argmin(np.abs(rates - rates.mean(axis=0)).sum(axis=1)))
    X, y = load_digits(return_X_y=True)
    X = X / 16
    rows = labels.draw_labels(y, 50, np.random.default_rng([0, 50, draw]))
    D = labels.squared_distances(X)
    spread = labels.label_spreading(labels.graph(*labels.nearest(D, chosen["spreading"]["k"])), [rows], y, 10, chosen["spreading"]["alpha"])[0]
    alone = labels.kernel_machine(X, D, rows, y, **chosen["kernel"])
    for guess, saved in ((spread, rates[draw, 0]), (alone, rates[draw, 1])):
        if abs(labels.score(guess, y, rows) - saved) > 0.002:
            raise ValueError("this draw does not give the saved result")
    place = TSNE(random_state=0, init="pca", perplexity=30).fit_transform(X)
    low, high = place.min(axis=0) - 4, place.max(axis=0) + 4
    for name, wrong, color in (("given", None, INK), ("alone", alone != y, WRONG), ("spread", spread != y, OURS)):
        fig, ax = drawing(349, 349, (low[0], high[0]), (low[1], high[1]))
        ax.scatter(*place.T, s=5, color=INK, lw=0)
        big = rows if wrong is None else np.flatnonzero(wrong)
        ax.scatter(*place[big].T, s=62 if wrong is None else 26, color=color, lw=1.2 if wrong is None else 0, edgecolors=GROUND)
        keep(fig, f"labels_{name}")


def spring() -> None:
    """Held-out spring 1000, the first one. Colour fills the gap between forecast and truth."""
    c = load_json("c_picture")
    t, truth = np.array(c["times"]) / c["period"], np.array(c["truth"])
    for name, color in (("plain", WRONG), ("taught", OURS)):
        fig, ax = drawing(790, 230, (-0.1, 8.05), (-1.5, 1.5))
        guess = np.array(c[name])
        ahead = t >= 4
        ax.fill_between(t[ahead], truth[ahead], guess[ahead], color=color, lw=0, alpha=0.55)
        ax.plot(t, truth, color=INK, lw=2.2)
        ax.plot(t[ahead], guess[ahead], color=color, lw=3)
        ax.plot(np.array(c["readings"][0]) / c["period"], c["readings"][1], "o", ms=6, color=INK, mec=GROUND, mew=0.8)
        keep(fig, f"spring_{name}")


def surface() -> None:
    """The loss surface as lines, seen from behind the valley: far lines first, each hiding what lies behind it. On it the path of the training."""
    s = np.load(RESULTS / "d_surface.npz")
    side = np.sign(s["path"][0, 0])                                             # the training starts on this side: far from the eye
    xs, ys, height = s["xs"] * side, s["ys"], np.log10(s["z"])
    shown = xs > -0.22 * np.ptp(xs)                                             # cut the near wall away, so that the bottom can be seen
    xs, height = xs[shown], height[:, shown]
    low, tall = height.min(), 0.5 * np.ptp(xs) / np.ptp(height)
    turn, rise = np.deg2rad(TURN), np.deg2rad(RISE)

    def on_sheet(x, y, z):
        far = x * np.cos(turn) + y * np.sin(turn)
        return y * np.cos(turn) - x * np.sin(turn), (z - low) * tall * np.cos(rise) + far * np.sin(rise)

    order = np.argsort(-xs)[::2]
    lines = [on_sheet(np.full_like(ys, xs[k]), ys, height[:, k]) for k in order]
    across, up = (np.array(v) for v in zip(*lines))
    fig, ax = drawing(1088, 530, (across.min() - 0.05, across.max() + 0.05), (up.min() - 0.15, up.max() + 0.15))
    for number, (h, v) in enumerate(lines):
        ax.fill_between(h, v, up.min() - 9, color=GROUND, lw=0, zorder=number)
        ax.plot(h, v, color=INK, lw=1.2, zorder=number + 0.5)
    h, v = on_sheet(s["path"][:, 0] * side, s["path"][:, 1], np.log10(s["drawn_loss"]))
    ax.plot(h, v, color=GROUND, lw=11, zorder=1000, solid_capstyle="round")
    ax.plot(h, v, color=OURS, lw=6, zorder=1001, solid_capstyle="round")
    for i in (0, -1):
        ax.plot(h[i], v[i], "o", ms=14, color=OURS, mec=GROUND, mew=2, zorder=1002)
    keep(fig, "surface")


def money_curves() -> dict[str, np.ndarray]:
    m = np.load(RESULTS / "e_money.npz")
    return {k: np.cumprod(1 + m[f"{SHOWN}_{k}"].astype(float)) for k in ("buy_and_hold", "up_net", "best_net")}


def money() -> None:
    curves = money_curves()
    top = max(c.max() for c in curves.values()) * 1.04
    for name, key, color in (("hold", "buy_and_hold", INK), ("up", "up_net", OURS), ("best", "best_net", WRONG)):
        fig, ax = drawing(349, 230, (0, len(curves[key])), (-0.03 * top, top))
        ax.axhline(1, color=INK, lw=1, dashes=(4, 4))
        ax.axhline(0, color=INK, lw=2)
        ax.plot(curves[key], color=color, lw=2.6)
        keep(fig, f"money_{name}")


def rows() -> None:
    """Small pictures for the five rows of the main picture."""
    draw, kept = decoder()
    boot = draw([np.median(kept["codes"][kept["truth"] == 9], axis=0)])
    tiles(boot, 1, OURS, "row_1", side=150)
    from sklearn.datasets import load_digits
    Image.fromarray(tinted(np.hstack([np.pad(load_digits().images[i] / 16, 1) for i in (3, 5)]), INK)).resize((300, 150), Image.LANCZOS).save(MADE / "row_2.png")
    c = load_json("c_picture")
    fig, ax = drawing(150, 90, (0, max(c["times"])), (-1.2, 1.2))
    ax.plot(c["times"], c["taught"], color=OURS, lw=2.5)
    keep(fig, "row_3")
    s = np.load(RESULTS / "d_surface.npz")
    fig, ax = drawing(150, 110, (s["xs"].min(), s["xs"].max()), (s["ys"].min(), s["ys"].max()))
    ax.contour(s["xs"], s["ys"], np.log10(s["z"]), levels=9, colors=INK, linewidths=1.2, linestyles="solid")
    ax.plot(*s["path"].T, color=OURS, lw=4, solid_capstyle="round")
    keep(fig, "row_4")
    curves = money_curves()
    fig, ax = drawing(150, 100, (0, len(curves["up_net"])), (0, max(c.max() for c in curves.values()) * 1.05))
    ax.plot(curves["buy_and_hold"][::20].repeat(20)[:len(curves["up_net"])], color=INK, lw=2)
    ax.plot(curves["best_net"], color=WRONG, lw=2.5)
    keep(fig, "row_5")


# ---- from page to picture

def mathml(found: re.Match) -> str:
    done = subprocess.run(["pandoc", "-f", "latex", "-t", "html", "--mathml"], input=f"${found[1]}$", capture_output=True, text=True, encoding="utf-8", check=True)
    math = re.search(r"<math.*?</math>", done.stdout, re.S)
    if not math or done.stderr:
        raise SystemExit(f"pandoc cannot read: {found[1]}\n{done.stderr}")
    plain = re.sub(r"<annotation.*?</annotation>", "", math[0], flags=re.S)
    return re.sub(r"<msup>(<mi>[^<]*</mi>)<mo[^>]*>([′″])</mo></msup>", r'<mrow>\1<mo lspace="0" rspace="0">\2</mo></mrow>', plain)   # the sign for a slope is raised already


# The title fills the width of the card: the size of its letters follows from its longest line. The line above it closes up until it fits.
FIT = """<script>document.fonts.ready.then(() => {const name = document.querySelector('h1'), lines = [...name.querySelectorAll('span')];
name.style.fontSize = Math.min(178, 100 * 1088 / Math.max(...lines.map(s => s.offsetWidth))) + 'px';
const field = document.querySelector('.top span');
for (let space = 0.07; field.getBoundingClientRect().right > 1144 && space > 0; space -= 0.01) field.style.letterSpacing = space.toFixed(2) + 'em'})</script>"""


def chrome() -> str:
    places = [os.environ.get("CHROME"), *map(shutil.which, ("google-chrome", "chromium", "chrome")), "C:/Program Files/Google/Chrome/Application/chrome.exe"]
    found = next((p for p in places if p and Path(p).exists()), None)
    if not found:
        raise SystemExit("Chrome not found: set CHROME to its path")
    return found


def filled(page: str) -> str:
    """The page with its numbers: what the picture must show."""
    return fill((HERE / f"{page}.html").read_text("utf-8"), names())


def stamp(page: str) -> str:
    return hashlib.sha256((filled(page) + (HERE / "card.css").read_text("utf-8")).encode()).hexdigest()[:16]


def photograph(page: str) -> None:
    text = filled(page)
    small = [s for s in re.findall(r"font(?:-size)?:[\d ]*?(\d+)px", text + (HERE / "card.css").read_text("utf-8")) if int(s) < SMALLEST]
    if small:
        raise SystemExit(f"letters of {small} px are too small for a phone (at least {SMALLEST})")
    source, target = HERE / f"{page}.rendered.html", IMAGES / f"{page}.png"
    text = re.sub(r"<tex>.*?</tex>[:.,)]+(?: \w+)?", r'<span class="whole">\g<0></span>', text)          # a sign stays with its first word
    source.write_text(re.sub(r"<tex>(.*?)</tex>", mathml, text, flags=re.S) + FIT, "utf-8")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        subprocess.run([chrome(), "--headless=new", "--disable-gpu", "--hide-scrollbars", "--allow-file-access-from-files", f"--user-data-dir={profile}", f"--window-size={WIDTH},{LONGEST + 600}",
                        "--virtual-time-budget=4000", f"--screenshot={target.resolve()}", source.resolve().as_uri()], capture_output=True, check=True, timeout=90)
    source.unlink()
    sheet = Image.open(target).convert("RGB")
    left, _, right, bottom = ImageChops.difference(sheet, Image.new("RGB", sheet.size, sheet.getpixel((2, 2)))).getbbox()
    sheet = sheet.crop((0, 0, WIDTH, min(bottom + 44, sheet.height)))
    note = PngInfo()
    note.add_text("made-from", stamp(page))
    sheet.save(target, optimize=True, pnginfo=note)
    sheet.resize((360, sheet.height * 360 // WIDTH), Image.LANCZOS).save(MADE / f"{page}-phone.png")
    print(f"{target.name}: {sheet.width} x {sheet.height}, {target.stat().st_size // 1024} KB")
    if right > WIDTH - MARGIN + 6 or left < MARGIN - 8:
        raise SystemExit(f"words run over the margin: ink from {left} to {right}, allowed {MARGIN} to {WIDTH - MARGIN}")
    if sheet.height > LONGEST:
        raise SystemExit(f"too long: {sheet.height}, at most {LONGEST}. Take something out")


PAGES = {"main": rows, "card-1": clothes, "card-2": fifty_labels, "card-3": spring, "card-4": surface, "card-5": money}

if __name__ == "__main__":
    MADE.mkdir(exist_ok=True)
    for page in [p for p in PAGES if not sys.argv[1:] or p.removeprefix("card-") in sys.argv[1:]]:
        PAGES[page]()
        photograph(page)
