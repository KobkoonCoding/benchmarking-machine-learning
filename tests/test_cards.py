"""The code printed on each card is run here and compared with the function of the package that it shortens."""
import html
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fiveideas import labels, physics_net, spring, vae, walk
from fiveideas.net import Net, log_softmax, one_hot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "draw"))
import cards  # noqa: E402

CARDS = cards.HERE


def run(card: int, **given) -> dict:
    page = (CARDS / f"card-{card}.html").read_text("utf-8")
    code = html.unescape(re.sub(r"<.*?>", "", re.search(r"<pre>(.*?)</pre>", page, re.S)[1]))
    space = {name: getattr(np, name) for name in ("exp", "log", "pi", "sum", "mean", "sqrt", "outer", "all")} | given
    exec(code, space)
    return space


def test_card_1_loss_of_the_autoencoder():
    rng = np.random.default_rng(0)
    model = vae.Autoencoder(784, 2, (16,))
    x, noise = rng.random((1, 784)), rng.standard_normal((1, 2))
    theta = model.start(0, x[0] * 0.9, 0.05, np.float64)
    shown = run(1, x=x, noise=noise, s2=np.exp(theta[-1]), encode=lambda v: model.encode(theta, v), decode=lambda z: model.decode(theta, z))
    assert shown["loss"] == pytest.approx(model.loss_and_gradient(theta, x, noise)[0], rel=1e-12)


def test_card_2_label_spreading():
    rng = np.random.default_rng(1)
    y = np.repeat([0, 1, 2], 40)
    X = rng.standard_normal((120, 5)) + 2.5 * np.eye(5)[y]
    W = labels.graph(*labels.nearest(labels.squared_distances(X), 5))
    rows = labels.draw_labels(y, 9, rng)
    Y = np.zeros((120, 3))
    Y[rows, y[rows]] = 1
    shown = run(2, W=W.toarray(), Y=Y, I=np.eye(120), alpha=0.95, solve=np.linalg.solve)
    assert np.array_equal(shown["guess"], labels.label_spreading(W, [rows], y, 3, 0.95)[0])


def test_card_3_loss_with_the_law():
    """The package scales time and height; undone here. The derivatives of the fitted curve come from differences."""
    s = spring.make("right", 3)
    t, y = spring.readings(s, 3)
    y = y - y.mean()
    end, k0 = 8 * 2 * np.pi / s.omega, 40.0
    plan = physics_net.Plan(weight=10.0, first=8.0, hidden=12, layers=1, steps=8, grow=False)
    f = physics_net.fit(t, y, end, plan, 0, 0.3, k0)
    size, h = np.sqrt(np.mean(y**2)), 1e-3
    u = lambda x: f.curve(x) / size
    shown = run(3, u=u, du=lambda x: (u(x + h) - u(x - h)) / (2 * h), ddu=lambda x: (u(x + h) - 2 * u(x) + u(x - h)) / h**2, t_read=t, y=y / size,
                t_all=np.linspace(0, end, plan.points), mu=f.mu, k=f.k, weight=plan.weight / k0**2)
    assert shown["loss"] == pytest.approx(f.loss, rel=1e-3)


def test_card_4_backpropagation():
    rng = np.random.default_rng(2)
    net = Net((6, 5, 4, 3))
    theta, X, target = net.start(0), rng.standard_normal((7, 6)), one_hot(rng.integers(0, 3, 7), 3)
    a = net.activations(theta, X)
    shown = run(4, a=a, p=np.exp(log_softmax(a[-1])), target=target, n=7, layers=3, W=[w for w, _ in net.unpack(theta)], dW={}, db={})
    for k, (dW, db) in enumerate(net.unpack(net.loss_and_gradient(theta, X, target)[1])):
        assert np.allclose(shown["dW"][k], dW, rtol=1e-12) and np.allclose(shown["db"][k], db, rtol=1e-12)


def test_card_5_walk_forward(monkeypatch):
    rng = np.random.default_rng(3)
    year = np.repeat(np.arange(2008, 2024), 12)
    X, back = rng.standard_normal((len(year), 4, 3)), rng.standard_normal((len(year), 4))

    def learned(past, up, now):
        """A stand-in for the network that depends on every row it is given."""
        rule = (past * (up[:, None] - 0.5)).sum(axis=0)
        return 1 / (1 + np.exp(-now @ rule))

    monkeypatch.setitem(walk.MODELS, "plain", learned)
    learn = lambda past, up: lambda now: learned(past.reshape(-1, 3), up.ravel(), now.reshape(-1, 3)).reshape(-1, 4)
    up = back > 0
    shown = run(5, X=X, up=up, year=year, gain={}, learn=learn)
    for T in range(2013, 2024):
        p = walk.forward(X, back, np.ones(back.shape, bool), year, T, "plain", 5, {})[0]
        assert shown["gain"][T] == pytest.approx(np.mean((p > 0.5) == up[year == T]) - np.mean(up[year == T]), abs=1e-12)
        assert np.array_equal(shown["hit"], (p > 0.5) == up[year == T]) or T < 2023


def test_dark_pictures_show_the_present_numbers():
    """Every dark picture carries a mark of the page it was photographed from. A changed number or word changes the mark."""
    for page in cards.PAGES:
        assert Image.open(cards.IMAGES / f"{page}.png").text["made-from"] == cards.stamp(page), f"python docs/draw/cards.py {page.removeprefix('card-')}"


def test_the_title_is_the_same_everywhere():
    root = CARDS.parents[2]
    title = re.search(r"^# (.+)$", (root / "README.md").read_text("utf-8"), re.M)[1]
    assert f"title  = {{{title}}}" in (root / "README.md").read_text("utf-8")
    assert f'title: "{title}"' in (root / "CITATION.cff").read_text("utf-8")
    card = html.unescape(re.sub(r"<.*?>", " ", (CARDS / "main.html").read_text("utf-8").split("rows")[0]))
    assert title.replace(":", "").lower() in " ".join(card.split()).lower()
