"""Part D: the network against PyTorch, the cost of a gradient, and the loss surface against the exact Hessian. Usage: part_d.py dev|run|time|picture"""
from __future__ import annotations

import sys
import time

import numpy as np
import torch
from sklearn.datasets import load_digits

from fiveideas import surface
from fiveideas.common import RESULTS, SETTINGS, load_json, save_json, side_by_side
from fiveideas.net import Net, one_hot
from fiveideas.optim import Momentum, batches
from fiveideas.stats import bootstrap

SIZES = (64, 32, 16, 10)
TRAIN, BATCH, SAVE_EVERY = 1000, 50, 10


def data(seed: int):
    X, y = load_digits(return_X_y=True)
    order = np.random.default_rng([seed, 1]).permutation(len(y))
    X, T = X[order] / 16, one_hot(y[order], 10)
    return X[:TRAIN], T[:TRAIN], X[TRAIN:], T[TRAIN:]


def train(net: Net, theta, X, T, rate: float, epochs: int, seed: int) -> np.ndarray:
    """The weights after every SAVE_EVERY steps, the start included."""
    rng, rule = np.random.default_rng([seed, 2]), Momentum(rate)
    state, path, step = rule.begin(theta), [theta], 0
    for _ in range(epochs):
        for rows in batches(len(X), BATCH, rng):
            theta, state = rule.step(theta, state, net.loss_and_gradient(theta, X[rows], T[rows])[1])
            step += 1
            if step % SAVE_EVERY == 0:
                path.append(theta)
    return np.array(path)


def train_pytorch(net: Net, theta, X, T, rate: float, epochs: int, seed: int) -> np.ndarray:
    """The same training by PyTorch, from the same start and with the same batches."""
    parts = [torch.tensor(p.copy(), requires_grad=True) for layer in net.unpack(theta) for p in layer]
    rng, rule = np.random.default_rng([seed, 2]), torch.optim.SGD(parts, rate, momentum=0.9)
    path, step = [theta], 0
    for _ in range(epochs):
        for rows in batches(len(X), BATCH, rng):
            z = torch.tensor(X[rows])
            for k in range(0, len(parts), 2):
                z = z @ parts[k] + parts[k + 1]
                z = torch.tanh(z) if k < len(parts) - 2 else z
            rule.zero_grad()
            torch.nn.functional.cross_entropy(z, torch.tensor(T[rows])).backward()
            rule.step()
            step += 1
            if step % SAVE_EVERY == 0:
                path.append(np.concatenate([p.detach().numpy().ravel() for p in parts]))
    return np.array(path)


def showing_downhill(net: Net, theta, H, planes: int, rng) -> float:
    """Share of random filter-normalised planes with a negative curvature somewhere in the plane."""
    found = [surface.seen_in_plane(H, surface.filter_direction(net, theta, rng), surface.filter_direction(net, theta, rng)) < 0 for _ in range(planes)]
    return float(np.mean(found))


def one_seed(job) -> dict:
    seed, rate, epochs, planes = job
    torch.set_num_threads(1)
    X, T, Xt, Tt = data(seed)
    net = Net(SIZES)
    path = train(net, net.start(seed), X, T, rate, epochs, seed)
    apart = np.abs(path - train_pytorch(net, path[0], X, T, rate, epochs, seed)).max(axis=1)
    end = path[-1]
    _, grad = net.loss_and_gradient(end, X, T)

    plane, seen, share = surface.path_plane(path)
    rng = np.random.default_rng([seed, 3])
    steps = np.diff(path, axis=0)
    walk_steps = rng.standard_normal(steps.shape)
    walk = surface.path_plane(np.vstack([np.zeros(net.size), np.cumsum(walk_steps, axis=0)]))
    flipped = surface.path_plane(np.vstack([np.zeros(net.size), np.cumsum(steps * rng.choice([-1, 1], (len(steps), 1)), axis=0)]))[2]
    shuffled = surface.path_plane(np.vstack([np.zeros(net.size), np.cumsum(rng.permutation(steps), axis=0)]))[2]
    true_loss = np.array([net.loss(p, X, T) for p in path])
    drawn_loss = np.array([net.loss(end + s @ plane, X, T) for s in seen])

    middle = len(path) // 10
    H = net.hessian(end, X, T)
    values, vectors = np.linalg.eigh(H)
    early = net.hessian(path[middle], X, T)
    early_values = np.linalg.eigvalsh(early)
    curved = [d @ H @ d for d in (surface.filter_direction(net, end, rng) for _ in range(planes))]
    way_down = min(net.loss(end + t * vectors[:, 0], X, T) for t in np.linspace(-3, 3, 121))

    return {
        "seed": seed, "weights": net.size, "saved_points": len(path),
        "train_loss": true_loss[-1], "train_accuracy": np.mean(net.probabilities(end, X).argmax(1) == T.argmax(1)),
        "test_accuracy": np.mean(net.probabilities(end, Xt).argmax(1) == Tt.argmax(1)),
        "apart_after_500": apart[500 // SAVE_EVERY], "apart_at_end": apart.max(),
        "share_path": share[:2].sum(), "share_walk": walk[2][:2].sum(), "share_flipped": flipped[:2].sum(), "share_shuffled": shuffled[:2].sum(),
        "true_loss_at_tenth": true_loss[middle], "drawn_loss_at_tenth": drawn_loss[middle],
        "median_drawn_over_true": np.median(drawn_loss[:-1] / true_loss[:-1]),
        "gradient_size": np.linalg.norm(grad), "downhill_directions": int((values < -1e-10).sum()),
        "lowest_curvature": values[0], "highest_curvature": values[-1],
        "loss_after_walking_down": way_down,
        "planes_showing_downhill": showing_downhill(net, end, H, planes, rng),
        "early_downhill_directions": int((early_values < -1e-10).sum()), "early_lowest_curvature": early_values[0],
        "early_highest_curvature": early_values[-1], "early_planes_showing_downhill": showing_downhill(net, path[middle], early, planes, rng),
        "mean_curvature_formula": surface.expected_curvature(net, end, H), "mean_curvature_measured": np.mean(curved),
        "mean_curvature_error": np.std(curved) / np.sqrt(planes),
    }


def picture(seed: int = 10) -> None:
    """The surface around the path of the first held-out seed, for the figure."""
    s = load_json("d", SETTINGS)
    X, T, *_ = data(seed)
    net = Net(SIZES)
    path = train(net, net.start(seed), X, T, s["rate"], s["epochs"], seed)
    plane, seen, _ = surface.path_plane(path)
    length = np.ptp(seen[:, 0])
    toward = np.sign(seen[0, 0])                                   # the start lies on this side of the end
    xs = np.linspace(-0.75, 1.25, 101) * length * toward
    ys = np.linspace(-0.75, 0.75, 101) * length
    np.savez_compressed(RESULTS / "d_surface.npz", xs=xs, ys=ys, z=surface.heights(net, path[-1], plane, xs, ys, X, T).astype("f4"), path=seen,
                        drawn_loss=np.array([net.loss(path[-1] + p @ plane, X, T) for p in seen]), true_loss=np.array([net.loss(p, X, T) for p in path]))


def development() -> None:
    rows = side_by_side(one_seed, [(s, rate, 100, 200) for rate in (0.02, 0.05, 0.1) for s in range(3)])
    for rate, group in zip((0.02, 0.05, 0.1), (rows[0:3], rows[3:6], rows[6:9])):
        print(rate, {k: np.round([r[k] for r in group], 14).tolist() for k in group[0] if k != "seed"})


def held_out(seeds=range(10, 20)) -> None:
    s = load_json("d", SETTINGS)
    rows = side_by_side(one_seed, [(k, s["rate"], s["epochs"], 1000) for k in seeds])
    keys = [k for k in rows[0] if k not in ("seed",)]
    summary = {k: bootstrap(lambda r: np.mean([rows[i][k] for i in r]), len(rows)) for k in keys}
    save_json("d", {"settings": s, "seeds": rows, "mean_and_interval": summary, "walk_theory": surface.random_walk_shares(2).sum()})


def timing(repeats: int = 30) -> None:
    X, T, *_ = data(0)
    net = Net(SIZES)
    theta = net.start(0)

    def seconds(call, times=40):
        begin = time.perf_counter()
        for _ in range(times):
            call()
        return (time.perf_counter() - begin) / times

    pairs = np.array([(seconds(lambda: net.loss(theta, X, T)), seconds(lambda: net.loss_and_gradient(theta, X, T))) for _ in range(repeats)])
    passes = 2 * net.size
    ratio = bootstrap(lambda r: np.median(passes * pairs[r, 0] / pairs[r, 1]), repeats)
    one = np.array([bootstrap(lambda r: np.median(pairs[r, 1] / pairs[r, 0]), repeats)])[0]
    begin = time.perf_counter()
    e = 1e-6
    central = np.array([(net.loss(theta + e * u, X, T) - net.loss(theta - e * u, X, T)) / (2 * e) for u in np.eye(net.size)])
    full = time.perf_counter() - begin
    grad = net.loss_and_gradient(theta, X, T)[1]
    multiplications = sum(a * b for a, b in zip(SIZES, SIZES[1:]))
    save_json("d_timing", {
        "weights": net.size, "passes_for_differences": passes, "loss_seconds": np.median(pairs[:, 0]), "gradient_seconds": np.median(pairs[:, 1]),
        "gradient_costs_passes": one, "times_cheaper": ratio, "differences_seconds_measured": full, "times_cheaper_measured": full / np.median(pairs[:, 1]),
        "multiplications_forward": multiplications, "multiplications_forward_and_back": 3 * multiplications - SIZES[0] * SIZES[1],
        "relative_error_of_differences": np.linalg.norm(central - grad) / np.linalg.norm(grad), "repeats": repeats})


if __name__ == "__main__":
    {"dev": development, "run": held_out, "time": timing, "picture": picture}[sys.argv[1]]()
