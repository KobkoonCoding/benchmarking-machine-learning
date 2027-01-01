"""Part A: clothes from two numbers. Usage: part_a.py dev 1|dev 2|straight|run|integral|report"""
from __future__ import annotations

import sys

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from fiveideas import evidence, ppca, vae
from fiveideas.common import RESULTS, ROOT, SETTINGS, load_json, save_json, side_by_side
from fiveideas.data import pictures
from fiveideas.stats import bootstrap_nested, crossing

NAMES = ["T-shirt", "trousers", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "boot"]
DEVELOPMENT, STRAIGHT = 10_000, (*range(1, 31), 35, 40, 50, 60, 80, 100, 150, 200)
MODELS = ROOT / "data" / "models"


def split():
    levels, labels = pictures("fashion")
    order = np.random.default_rng(2026).permutation(len(levels))
    held, rest = order[:DEVELOPMENT], order[DEVELOPMENT:]
    return levels[rest], labels[rest], levels[held], labels[held]


def one_trial(job):
    code, hidden, rate, decay, epochs, seed = job
    levels, _, held, _ = split()
    model = vae.Autoencoder(784, code, tuple(hidden))
    _, course = vae.train(model, levels, held, seed, epochs, rate, decay=decay)
    best = int(np.argmax([c[1] for c in course]))
    return {"code": code, "hidden": hidden, "rate": rate, "decay": decay, "epochs": epochs, "best_epoch": best + 1,
            "bound": course[best][1], "train_bound": course[best][0], "last": course[-1][1]}


SMALL, LARGE = (512, 256, 64), (1024, 512, 128)
ROUNDS = {  # (code, hidden, rate, decay, epochs, seed)
    "1": [(2, h, r, d, 15, 0) for h, r, d in [((512, 256), 1e-3, 0), ((512, 256), 2e-3, 0), (SMALL, 1e-3, 0), (SMALL, 2e-3, 0), (SMALL, 1e-3, 0.01), (LARGE, 1e-3, 0),
                                              ((512, 256, 128, 64), 1e-3, 0), (SMALL, 5e-4, 0)]],
    "2": [(2, SMALL, 2e-3, 0, 60, 0), (2, SMALL, 4e-3, 0, 60, 0), (2, LARGE, 2e-3, 0, 60, 0), (2, LARGE, 1e-3, 0, 60, 0), (2, (512, 256, 128, 64), 2e-3, 0, 60, 0),
          (20, SMALL, 2e-3, 0, 60, 0), (20, LARGE, 2e-3, 0, 60, 0), (2, SMALL, 2e-3, 0, 120, 0)]}


def development(number: str) -> None:
    trials = ROUNDS[number]
    rows = side_by_side(one_trial, trials)
    levels, _, held, _ = split()
    s = ppca.spectrum(vae.dequantise(levels, np.random.default_rng(0)))
    fixed = vae.dequantise(held, np.random.default_rng(99))
    straight = {k: ppca.log_likelihood(s, k, fixed).mean() for k in (1, 2, 5, 10, 15, 20, 30, 50, 100)}
    save_json(f"dev_a{number}", {"trials": sorted(rows, key=lambda r: -r["bound"]), "straight": straight})
    for r in sorted(rows, key=lambda r: -r["bound"]):
        print(r)
    print({k: round(v, 1) for k, v in straight.items()})


def straight_check(job) -> dict:
    """Train an autoencoder without hidden layers; its best possible bound is the exact likelihood of probabilistic PCA."""
    code, seed = job
    levels, _, held, _ = split()
    model = vae.Autoencoder(784, code, ())
    theta, _ = vae.train(model, levels, held, seed, 40, 1e-2, warm=1)
    X = vae.dequantise(levels, np.random.default_rng(5))
    s = ppca.spectrum(X)
    exact = ppca.log_likelihood(s, code, X)
    bound = np.concatenate([model.bound(theta, X[i:i + 5000], np.random.default_rng([6, i]), 4) for i in range(0, len(X), 5000)])
    return {"code": code, "seed": seed, "exact_optimum": exact.mean(), "reached": bound.mean(), "short_by": exact.mean() - bound.mean(),
            "noise_variance_optimum": s.values[code:].mean(), "noise_variance_reached": np.exp(float(theta[-1]))}


def straight() -> None:
    save_json("a_straight", side_by_side(straight_check, [(2, 0), (2, 1), (2, 2), (10, 0)]))


def neighbours(train_codes, train_labels, codes) -> np.ndarray:
    return KNeighborsClassifier(15).fit(train_codes, train_labels).predict(codes)


def one_model(job) -> None:
    """Train one autoencoder, save it, then measure it on the official test pictures. What is already saved is not computed again."""
    code, seed, s = job
    MODELS.mkdir(parents=True, exist_ok=True)
    done, trained = MODELS / f"a_{code}_{seed}.npz", MODELS / f"a_{code}_{seed}_weights.npz"
    if done.exists():
        return
    levels, labels, held, _ = split()
    model = vae.Autoencoder(784, code, tuple(s["hidden"]))
    if not trained.exists():
        theta, course = vae.train(model, levels, held, seed, s["epochs"], s["rate"], decay=s["decay"])
        np.savez(trained, theta=theta, course=np.array(course))
    kept = np.load(trained)
    theta, course = kept["theta"], kept["course"]
    test, truth = pictures("fashion", "t10k")
    X = vae.dequantise(test, np.random.default_rng(1))
    m, l = model.encode(theta, X)
    out = {
        "bound": model.bound(theta, X, np.random.default_rng([seed, 11]), 10),
        "tighter": evidence.importance_bound(model, theta, X[:2000], np.random.default_rng([seed, 12]), 500),
        "square": np.mean((model.decode(theta, m) - X).astype(np.float64) ** 2, axis=1),
        "used": np.var(m, axis=0), "variance": np.exp(theta[-1]), "guess": neighbours(model.encode(theta, levels / np.float32(256))[0], labels, m),
        "truth": truth, "codes": m, "spread": np.exp(l / 2), "course": course}
    np.savez_compressed(done, theta=theta, **out)
    print("measured", code, seed, flush=True)


FEW = 1000                                                      # test pictures for the integral over the code


def one_integral(job) -> None:
    seed, s = job
    model = vae.Autoencoder(784, 2, tuple(s["hidden"]))
    X = vae.dequantise(pictures("fashion", "t10k")[0], np.random.default_rng(1))[:FEW]
    theta = np.load(MODELS / f"a_2_{seed}.npz")["theta"]
    np.savez_compressed(MODELS / f"a_integral_{seed}.npz", value=evidence.peak_integral(model, theta, X), more_peaks=evidence.peak_integral(model, theta, X[:200], peaks=10, side=49, width=6.0))


def integrals() -> None:
    s = load_json("a", SETTINGS)
    side_by_side(one_integral, [(seed, s) for seed in range(s["seeds"])])


def held_out(codes: str = "", seeds: str = "") -> None:
    """All models, or only some: `part_a.py run 20 1,2,3,4`."""
    s = load_json("a", SETTINGS)
    wanted = [int(c) for c in codes.split(",")] if codes else s["codes"]
    runs = [int(k) for k in seeds.split(",")] if seeds else range(s["seeds"])
    side_by_side(one_model, [(code, seed, s) for code in wanted for seed in runs])


def report() -> None:
    s = load_json("a", SETTINGS)
    levels, labels, *_ = split()
    everything = ppca.spectrum(vae.dequantise(pictures("fashion")[0], np.random.default_rng(0)))
    test, truth = pictures("fashion", "t10k")
    X = vae.dequantise(test, np.random.default_rng(1))
    line = np.stack([ppca.log_likelihood(everything, k, X) for k in STRAIGHT])
    line_square = np.stack([np.mean((ppca.rebuild(everything, k, X) - X) ** 2, axis=1) for k in STRAIGHT])
    runs = {(c, k): dict(np.load(MODELS / f"a_{c}_{k}.npz")) for c in s["codes"] for k in range(s["seeds"])}
    n, seeds = len(X), s["seeds"]

    def resampled(statistic):
        return bootstrap_nested(statistic, n, seeds, 1000)

    summary = {}
    for c in s["codes"]:
        own = [runs[c, k] for k in range(seeds)]
        bound, square = np.stack([o["bound"] for o in own]), np.stack([o["square"] for o in own])
        right = np.stack([o["guess"] == truth for o in own])
        row = {
            "bound": resampled(lambda r, q: np.mean([bound[k][r].mean() for k in q])),
            "tighter_minus_bound": np.mean([o["tighter"].mean() - o["bound"][:2000].mean() for o in own]),
            "square": resampled(lambda r, q: np.mean([square[k][r].mean() for k in q])),
            "bits_per_pixel": -bound.mean() / (784 * np.log(2)) + 8,
            "straight_numbers_by_likelihood": resampled(lambda r, q: crossing(STRAIGHT, line[:, r].mean(axis=1), np.mean([bound[k][r].mean() for k in q]))),
            "straight_numbers_by_error": resampled(lambda r, q: crossing(STRAIGHT, -line_square[:, r].mean(axis=1), -np.mean([square[k][r].mean() for k in q]))),
            "numbers_used": [int(np.sum(o["used"] > 0.01)) for o in own], "noise_variance": np.mean([o["variance"] for o in own]),
            "kind_right": resampled(lambda r, q: np.mean([right[k][r].mean() for k in q])),
            "kind_right_by_class": {NAMES[j]: right[:, truth == j].mean() for j in range(10)},
            "bound_by_seed": bound.mean(axis=1), "square_by_seed": square.mean(axis=1)}
        if c == 2:
            near = [np.load(MODELS / f"a_integral_{k}.npz") for k in range(seeds)]
            exact = np.stack([q["value"] for q in near])
            row |= {"integral_minus_bound": np.mean(exact - bound[:, :FEW]), "finer_search_changes_the_mean_by": max(abs(np.mean(q["more_peaks"] - q["value"][:200])) for q in near),
                    "straight_numbers_by_integral": bootstrap_nested(lambda r, q: crossing(STRAIGHT, line[:, r].mean(axis=1), np.mean([exact[k][r].mean() for k in q])), FEW, seeds, 1000),
                    "taken_for": np.mean([[[np.mean(o["guess"][truth == a] == b) for b in range(10)] for a in range(10)] for o in own], axis=0)}
        summary[c] = row
    flat = levels / 256.0
    straight_kinds = {k: np.mean(neighbours(ppca.codes(everything, k, flat), labels, ppca.codes(everything, k, X)) == truth) for k in (2, 5, 10, 20)}
    save_json("a", {"settings": s, "autoencoder": summary,
                    "straight": {"k": STRAIGHT, "log_likelihood": line.mean(axis=1), "square": line_square.mean(axis=1), "kind_right": straight_kinds,
                                 "kind_right_from_pixels": np.mean(neighbours(flat, labels, X) == truth)}, "names": NAMES})
    best = max(range(seeds), key=lambda k: runs[2, k]["course"][:, 1].max())  # chosen on development pictures
    chosen = runs[2, best]
    model = vae.Autoencoder(784, 2, tuple(s["hidden"]))
    np.savez_compressed(RESULTS / "a_pictures.npz", seed=best, codes=chosen["codes"].astype("f4"), truth=truth.astype("u1"),
                        decoder=chosen["theta"][model.cut[0]:model.cut[1]].astype("f2"), hidden=s["hidden"])


if __name__ == "__main__":
    {"dev": development, "straight": straight, "run": held_out, "integral": integrals, "report": report}[sys.argv[1]](*sys.argv[2:])
