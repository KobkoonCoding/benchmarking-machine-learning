"""Part B: what are unlabelled pictures worth? Usage: part_b.py dev|published|run|harm|report"""
from __future__ import annotations

import sys
from functools import lru_cache

import numpy as np
from sklearn.datasets import load_digits

from fiveideas import labels as L
from fiveideas.common import ROOT, SETTINGS, load_json, save_json, side_by_side
from fiveideas.data import cifar_batch, fetch, pictures
from fiveideas.stats import bootstrap, crossing

BUDGETS = (10, 20, 50, 100, 200, 500)
LONGER = (*BUDGETS, 1000)          # labels-only classifiers, to read the exchange rate
HELD_OUT = ("digits", "fashion", "cifar")
CACHE = ROOT / "data" / "cache"
ONLY_LABELS = ("logistic", "kernel", "nearest")
WITH_UNLABELLED = ("spreading", "laplace", "poisson", "self")
DRAWS, CHUNK, FOLDS = 100, 5, 5


def raw(which: str) -> tuple[np.ndarray, np.ndarray]:
    if which == "digits":
        X, y = load_digits(return_X_y=True)
        return X / 16, y
    X, y = cifar_batch() if which == "cifar" else pictures(which)
    if len(X) > 10_000:
        rows = np.random.default_rng(2026).permutation(len(X))[:10_000]
        X, y = X[rows], y[rows]
    return (X / 255).astype(np.float32), y


@lru_cache(maxsize=1)
def load(which: str) -> dict:
    """Pictures, labels, distances (read from disk), 30 nearest neighbours and 50 principal components."""
    folder = CACHE / which
    X, y = raw(which)
    return {"X": X, "y": y, "D": np.load(folder / "D.npy", mmap_mode="r"), "P": np.load(folder / "P.npy"), "index": np.load(folder / "index.npy"), "square": np.load(folder / "square.npy")}


def prepare(which: str) -> None:
    folder = CACHE / which
    if (folder / "P.npy").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    X, _ = raw(which)
    D = L.squared_distances(X)
    index, square = L.nearest(D, 30)
    centred = X - X.mean(axis=0)
    _, vectors = np.linalg.eigh(centred.T @ centred)
    for name, value in (("D", D), ("index", index), ("square", square), ("P", centred @ vectors[:, ::-1][:, :50])):
        np.save(folder / f"{name}.npy", value)


def graph_of(d: dict, k: int):
    return L.graph(d["index"][:, :k], d["square"][:, :k])


def guess(method: str, s: dict, d: dict, draws: list[np.ndarray], y: np.ndarray, W=None) -> np.ndarray:
    """One row of guesses for each draw. `s` holds the settings of the method."""
    if method in ("spreading", "laplace", "poisson"):
        W = graph_of(d, s["k"]) if W is None else W
        if method == "spreading":
            return L.label_spreading(W, draws, y, 10, s["alpha"])
        return (L.laplace_learning if method == "laplace" else L.poisson_learning)(W, draws, y, 10)
    one = {"logistic": lambda r: L.logistic(d["X"], d["D"], r, y, s["C"]), "kernel": lambda r: L.kernel_machine(d["X"], d["D"], r, y, s["C"], s["g"]),
           "nearest": lambda r: L.nearest_label(d["X"], d["D"], r, y), "self": lambda r: L.self_training(d["P"], r, y, s["C"], s["sure"])}[method]
    return np.array([one(r) for r in draws])


def draws_of(which: str, y, n: int, numbers) -> list[np.ndarray]:
    return [L.draw_labels(y, n, np.random.default_rng([HELD_OUT.index(which) if which in HELD_OUT else 9, n, k])) for k in numbers]


# ---- development: MNIST only

GRID = {
    "spreading": [{"k": k, "alpha": a} for k in (5, 10, 15, 20) for a in (0.5, 0.8, 0.9, 0.95, 0.99, 0.999)],
    "laplace": [{"k": k} for k in (5, 10, 15, 20)], "poisson": [{"k": k} for k in (5, 10, 15, 20)],
    "self": [{"C": c, "sure": q} for c in (3, 30, 300) for q in (0.8, 0.95, 0.99)],
    "logistic": [{"C": c} for c in (1, 3, 10, 30, 100, 300, 1000)],
    "kernel": [{"C": c, "g": g} for c in (1, 10, 100) for g in (0.1, 0.3, 1.0, 3.0)], "nearest": [{}]}


def trial(job) -> list[float]:
    method, s = job
    d = load("mnist")
    return [float(np.mean([L.score(g, d["y"], r) for g, r in zip(guess(method, s, d, rows, d["y"]), rows)]))
            for rows in (draws_of("mnist", d["y"], n, range(10)) for n in BUDGETS)]


def development() -> None:
    prepare("mnist")
    jobs = [(m, s) for m, grid in GRID.items() for s in grid]
    jobs.sort(key=lambda j: j[0] != "self")
    rows = side_by_side(trial, jobs)
    table = {m: sorted(({**s, "by_budget": r, "mean": np.mean(r)} for (n, s), r in zip(jobs, rows) if n == m), key=lambda t: -t["mean"]) for m in GRID}
    save_json("dev_b", table)
    chosen = {m: {k: v for k, v in t[0].items() if k not in ("by_budget", "mean")} for m, t in table.items()}
    save_json("b", {"chosen_on": "MNIST, 10,000 pictures, 10 draws, mean accuracy over 10 to 500 labels", **chosen}, SETTINGS)


# ---- the published table

PUBLISHED = {"laplace": [18.4, 32.5, 44.0, 52.2, 57.9], "poisson": [60.8, 66.1, 69.6, 71.2, 72.4]}


def published_chunk(job) -> list[float]:
    method, per_class, chunk = job
    y = np.load(fetch("graph/FashionMNIST_labels.npz"), allow_pickle=False)["labels"].astype(int)
    lists = np.load(fetch("graph/FashionMNIST_vae.npz"), allow_pickle=False)
    W = L.graph(lists["J"][:, 1:11], lists["D"][:, 1:11] ** 2)
    rng = np.random.default_rng([per_class, chunk])
    draws = [np.concatenate([rng.choice(np.flatnonzero(y == c), per_class, replace=False) for c in range(10)]) for _ in range(10)]
    found = (L.laplace_learning if method == "laplace" else L.poisson_learning)(W, draws, y, 10)
    return [100 * L.score(g, y, r) for g, r in zip(found, draws)]


def published() -> None:
    jobs = [(m, p, c) for m in PUBLISHED for p in range(1, 6) for c in range(10)]
    rows = side_by_side(published_chunk, jobs)
    out = {}
    for m, theirs in PUBLISHED.items():
        ours = [np.concatenate([r for (a, b, _), r in zip(jobs, rows) if (a, b) == (m, p)]) for p in range(1, 6)]
        out[m] = {"published": theirs, "ours": [o.mean() for o in ours], "spread_of_draws": [o.std() for o in ours], "largest_gap": max(abs(o.mean() - t) for o, t in zip(ours, theirs))}
    save_json("b_published", {"source": "Calder and others 2020, Table 2, arXiv 2006.11184", "draws": 100, **out})


# ---- held-out sets

def cross_validated(s, d, rows, rng) -> dict[str, float]:
    """Accuracy inside the labels at hand: each fifth of them is guessed from the other four."""
    y, folds = d["y"], np.array_split(rng.permutation(rows), FOLDS)
    parts = [np.setdiff1d(rows, f) for f in folds]
    return {m: float(np.mean(np.concatenate([g[f] == y[f] for g, f in zip(guess(m, s[m], d, parts, y), folds)]))) for m in ("spreading", *ONLY_LABELS)}


def chunk_of_draws(job) -> list[dict]:
    which, n, numbers = job
    s, d = load_json("b", SETTINGS), load(which)
    y, rows = d["y"], draws_of(which, d["y"], n, numbers)
    methods = ONLY_LABELS if n == 1000 else (*ONLY_LABELS, *WITH_UNLABELLED)
    found = {m: [L.score(g, y, r) for g, r in zip(guess(m, s[m], d, rows, y), rows)] for m in methods}
    inside = [cross_validated(s, d, r, np.random.default_rng([n, k])) if 50 <= n <= 500 else None for r, k in zip(rows, numbers)]
    return [{"set": which, "n": n, "draw": k, "right": {m: found[m][i] for m in methods}, "inside": inside[i]} for i, k in enumerate(numbers)]


def held_out() -> None:
    """Saves each set when it is finished; a set already saved under data/models is not computed again."""
    kept = []
    for which in HELD_OUT:
        part = ROOT / "data" / "models"
        if not (part / f"b_{which}.json").exists():
            prepare(which)
            jobs = [(which, n, range(c, c + CHUNK)) for n in reversed(LONGER) for c in range(0, DRAWS, CHUNK)]
            save_json(f"b_{which}", [r for chunk in side_by_side(chunk_of_draws, jobs) for r in chunk], part)
        kept += load_json(f"b_{which}", part)
    save_json("b_draws", kept)


def harm_draw(job) -> dict:
    """Digits, 50 labels (five of each class, so that the labels themselves are never the cause)."""
    kind, amount, draw = job
    s, d = load_json("b", SETTINGS), load("digits")
    rng = np.random.default_rng([77, draw])
    y, k = d["y"], s["spreading"]["k"]
    rows = np.concatenate([rng.choice(np.flatnonzero(y == c), 5, replace=False) for c in range(10)])
    keep = np.arange(len(y))
    if kind == "unequal":
        free = np.setdiff1d(keep, rows)
        few = free[y[free] % 2 == 1]
        keep = np.sort(np.concatenate([rows, free[y[free] % 2 == 0], rng.permutation(few)[:round(len(few) / amount)]]))
    part = {**d, "X": d["X"][keep], "y": y[keep], "D": np.asarray(d["D"])[np.ix_(keep, keep)]}
    index, square = L.nearest(part["D"], k)
    if kind == "wrong_links":
        index = L.rewire(index, amount, rng)
    here = np.searchsorted(keep, rows)
    free = np.setdiff1d(np.arange(len(keep)), here)

    def by_class(g):
        return np.mean([np.mean(g[free][part["y"][free] == c] == c) for c in range(10)])

    W = L.graph(index, square)
    return {"kind": kind, "amount": amount, "draw": draw, "agreement": L.agreement(index, part["y"]),
            "right": {m: by_class(guess(m, s[m], part, [here], part["y"], W if m == "spreading" else None)[0]) for m in ("spreading", *ONLY_LABELS)}}


def harm() -> None:
    prepare("digits")
    jobs = [(kind, a, k) for kind, amounts in (("wrong_links", (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)), ("unequal", (1, 2, 5, 10))) for a in amounts for k in range(DRAWS)]
    save_json("b_harm", side_by_side(harm_draw, jobs))


# ---- report

def report() -> None:
    s = load_json("b", SETTINGS)
    rows = load_json("b_draws")
    out = {"settings": s, "sets": {}}
    for which in HELD_OUT:
        d = load(which)
        right = {m: np.array([[next(r["right"][m] for r in rows if (r["set"], r["n"], r["draw"]) == (which, n, k)) for k in range(DRAWS)]
                              for n in (LONGER if m in ONLY_LABELS else BUDGETS)]) for m in (*ONLY_LABELS, *WITH_UNLABELLED)}
        means = np.array([right[m].mean(axis=1) for m in ONLY_LABELS])
        rival = np.array([right[ONLY_LABELS[means[:, i].argmax()]][i] for i in range(len(LONGER))])  # the best one on the test pictures
        spread = right["spreading"]

        def worth(i):
            def statistic(r):
                return np.exp(crossing(np.log(LONGER), np.maximum.accumulate(rival[:, r].mean(axis=1)), spread[i][r].mean()))
            return bootstrap(statistic, DRAWS)

        inside = [r for r in rows if r["set"] == which and r["inside"]]
        rule = {}
        for n in (50, 100, 200, 500):
            told = []
            for r in (r for r in inside if r["n"] == n):
                label_only = max(ONLY_LABELS, key=lambda m: r["inside"][m])
                pick = "spreading" if r["inside"]["spreading"] >= r["inside"][label_only] else label_only
                other = label_only if pick == "spreading" else "spreading"
                told.append((r["right"][pick] >= r["right"][other], r["right"][pick], max(r["right"][pick], r["right"][other]), pick == "spreading"))
            told = np.array(told, float)
            rule[n] = {"right_side": bootstrap(lambda q: told[q, 0].mean(), len(told)), "accuracy_lost": (told[:, 2] - told[:, 1]).mean(), "picks_spreading": told[:, 3].mean()}
        out["sets"][which] = {
            "pictures": len(d["y"]), "agreement": L.agreement(d["index"][:, :s["spreading"]["k"]], d["y"]),
            "accuracy": {m: {n: bootstrap(lambda r: v[i][r].mean(), DRAWS) for i, n in enumerate(LONGER[:len(v)])} for m, v in right.items()},
            "best_labels_only": {n: ONLY_LABELS[means[:, i].argmax()] for i, n in enumerate(LONGER)},
            "gain": {n: bootstrap(lambda r: (spread[i] - rival[i])[r].mean(), DRAWS) for i, n in enumerate(BUDGETS)},
            "labels_replaced": {n: worth(i) for i, n in enumerate(BUDGETS)}, "rule": rule}
    harmed = load_json("b_harm")
    out["harm"] = {}
    for kind in ("wrong_links", "unequal"):
        table = []
        for a in sorted({r["amount"] for r in harmed if r["kind"] == kind}):
            here = [r for r in harmed if r["kind"] == kind and r["amount"] == a]
            alone = max(ONLY_LABELS, key=lambda m: np.mean([r["right"][m] for r in here]))
            gain = np.array([r["right"]["spreading"] - r["right"][alone] for r in here])
            table.append({"amount": a, "agreement": np.mean([r["agreement"] for r in here]), "spreading": np.mean([r["right"]["spreading"] for r in here]),
                          "labels_only": np.mean([r["right"][alone] for r in here]), "best_labels_only": alone, "gain": bootstrap(lambda r: gain[r].mean(), len(gain))})
        out["harm"][kind] = table
    line = out["harm"]["wrong_links"]
    out["harm"]["agreement_where_gain_is_zero"] = crossing([-t["agreement"] for t in line], [-t["gain"][0] for t in line], 0) * -1
    save_json("b", out)


if __name__ == "__main__":
    {"dev": development, "published": published, "run": held_out, "harm": harm, "report": report}[sys.argv[1]]()
