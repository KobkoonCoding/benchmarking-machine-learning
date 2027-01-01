"""Part C: what is an equation worth? Usage: part_c.py dev|run|study|real|rhythm|report|picture"""
from __future__ import annotations

import io
import sys
import zipfile

import numpy as np

from fiveideas import physics_net as P
from fiveideas import rhythm
from fiveideas import spring as S
from fiveideas.common import SETTINGS, load_json, save_json, side_by_side
from fiveideas.data import fetch
from fiveideas.stats import bootstrap, crossing

K0, MU0 = (2 * np.pi) ** 2, 0.3                  # first guess of every method: one swing for each unit of time, a little friction
W_RANGE, D_MAX = (2 * np.pi * 0.7, 2 * np.pi * 1.4), 0.6
KINDS = ("right", "square", "dry")
EXTRA = (0, 2, 4, 8, 16, 32, 64)
HELD = range(1000, 1100)

GRID = {
    "taught": [{"weight": w, "first": f, "hidden": 48, "layers": 1} for w in (0.1, 1, 10, 100) for f in (8, 16)]
              + [{"weight": w, "first": 8, "hidden": 24, "layers": 2} for w in (1, 10)] + [{"weight": w, "first": 8, "hidden": 48, "layers": 1, "grow": False} for w in (1, 10)],
    "plain": [{"weight": 0, "first": f, "decay": d, "hidden": 48, "layers": 1} for f in (4, 8, 16) for d in (1e-6, 1e-4, 1e-2)]
             + [{"weight": 0, "first": 8, "decay": d, "hidden": 24, "layers": 2} for d in (1e-6, 1e-4, 1e-2)]
             + [{"weight": 0, "first": 8, "decay": d, "hidden": 48, "layers": 1} for d in (1e-1, 1.0)]}


def errors_of(curve, s: S.Spring) -> float:
    ahead = S.forecast_times(s)
    return S.relative_error(curve(ahead), S.motion(s, ahead))


def network(plan: dict, s: S.Spring, t, y, seed: int) -> P.Fit:
    return P.fit(t, y, (S.LEARN + S.AHEAD) * 2 * np.pi / s.omega, P.Plan(**plan), seed, MU0, K0)


def trial(job) -> float:
    plan, kind, seed = job
    s = S.make(kind, seed)
    return errors_of(network(plan, s, *S.readings(s, seed), seed).curve, s)


def development() -> None:
    """40 springs, split over the three kinds. The plain network is also tuned with 16 extra readings ahead."""
    cases = [(KINDS[k % 3], k) for k in range(40)]
    jobs = [(plan, *c) for grid in GRID.values() for plan in grid for c in cases]
    found = np.array(side_by_side(trial, jobs)).reshape(-1, len(cases))
    plans = [(name, plan) for name, grid in GRID.items() for plan in grid]
    helped = np.array(side_by_side(trial_with_help, [(plan, *c) for plan in GRID["plain"] for c in cases])).reshape(-1, len(cases))
    table = {name: [{**plan, "median_error": np.median(e), "worst_tenth": np.quantile(e, 0.9)} for (n, plan), e in zip(plans, found) if n == name] for name in GRID}
    for row, e in zip(table["plain"], helped):
        row["median_error_with_16_ahead"] = np.median(e)
    save_json("dev_c", table)
    best = min(range(len(GRID["taught"])), key=lambda i: table["taught"][i]["median_error"])
    plain = min(range(len(GRID["plain"])), key=lambda i: table["plain"][i]["median_error"])
    plain_helped = min(range(len(GRID["plain"])), key=lambda i: table["plain"][i]["median_error_with_16_ahead"])
    save_json("c", {"chosen_on": "40 development springs, median forecast error", "taught": GRID["taught"][best], "plain": GRID["plain"][plain],
                    "plain_with_readings_ahead": GRID["plain"][plain_helped]}, SETTINGS)


def trial_with_help(job) -> float:
    plan, kind, seed = job
    s = S.make(kind, seed)
    return errors_of(network(plan, s, *S.readings(s, seed, 16), seed).curve, s)


def one_spring(job) -> dict:
    kind, seed = job
    plans = load_json("c", SETTINGS)
    s = S.make(kind, seed)
    t, y = S.readings(s, seed)
    p = S.least_squares_fit(t, y, W_RANGE, D_MAX)
    taught = network(plans["taught"], s, t, y, seed)
    plain = {m: errors_of(network(plans["plain_with_readings_ahead" if m else "plain"], s, *S.readings(s, seed, m), seed).curve, s) for m in EXTRA}
    d, w = taught.mu / 2, np.sqrt(max(taught.k - taught.mu**2 / 4, 1e-9))
    solved = np.concatenate([[d, w], np.linalg.lstsq(S._basis(t, d, w, False), y, rcond=None)[0]])  # the network's constants, but the equation solved exactly
    return {"kind": kind, "seed": seed, "least_squares": errors_of(lambda x: S.solution(p, x), s), "taught": errors_of(taught.curve, s),
            "taught_constants_solved": errors_of(lambda x: S.solution(solved, x), s), "plain": plain,
            "mu": {"least_squares": S.constants(p)[0], "taught": taught.mu, "truth": 2 * s.strength * s.omega if kind == "right" else None},
            "k": {"least_squares": S.constants(p)[1], "taught": taught.k, "truth": s.omega**2}}


def held_out() -> None:
    save_json("c_springs", side_by_side(one_spring, [(k, seed) for seed in HELD for k in KINDS]))


def without_equation(job) -> dict:
    """Two statistical forecasters that do not know the equation, on the same springs, readings and extra readings."""
    kind, seed = job
    s = S.make(kind, seed)
    ahead = S.forecast_times(s)
    return {"kind": kind, "seed": seed, **{g: {m: S.relative_error(rhythm.forecast(g, *S.readings(s, seed, m), ahead), S.motion(s, ahead)) for m in EXTRA} for g in ("smooth", "wave")}}


def rhythms() -> None:
    save_json("c_rhythm", side_by_side(without_equation, [(k, seed) for seed in HELD for k in KINDS]))


# ---- the public study: mu = 4, k = 400, 20 noisy readings on [0, 1]

def study_draw(seed: int) -> dict:
    s = S.Spring("right", 20.0, 0.1, 1.0, 0.0)  # u(0) = 1, u'(0) = 0
    rng = np.random.default_rng([seed, 44])
    t = np.sort(rng.uniform(0, 1, 20))
    y = S.motion(s, t) + 0.05 * rng.standard_normal(20)
    p = S.least_squares_fit(t, y, (10, 30), 8.0)
    exact = np.array([2.0, np.sqrt(396), 1.0, 2 / np.sqrt(396)])
    grid = np.linspace(0, 1, 500)
    out = {"seed": seed, "best_possible": S.best_possible_spread(exact, t, 0.05), "least_squares": S.constants(p),
           "least_squares_curve": np.sqrt(np.mean((S.solution(p, grid) - S.motion(s, grid)) ** 2))}
    bar = float(np.mean((S.solution(p, t) - y) ** 2))
    for weight in (0.01, 1.0, 100.0):  # 1 = equal weights of data and equation, residual divided by 100 as in the study; first guess (1, 100) as in the study, and two more
        f = P.fit_from([(1.0, 100.0), (1.0, 250.0), (1.0, 625.0)], t, y, 1.0, P.Plan(weight, first=8.0, hidden=48, layers=1, points=200, grow=False), seed, 100.0, bar)
        out[f"network_{weight:g}"] = (f.mu, f.k)
        out[f"network_{weight:g}_finished"] = bool(f.loss <= bar / np.mean((y - y.mean()) ** 2) * 1.001)
        out[f"network_{weight:g}_curve"] = np.sqrt(np.mean((f.curve(grid) - S.motion(s, grid)) ** 2))
    return out


def study() -> None:
    save_json("c_study", side_by_side(study_draw, range(200)))


# ---- a real spring

def recording(name: str) -> tuple[np.ndarray, np.ndarray]:
    with zipfile.ZipFile(fetch("spring/mass_spring_data.zip")) as archive:
        table = np.loadtxt(io.StringIO(archive.read(f"mass_spring_data/{name}.txt").decode("utf-8", "replace")), skiprows=2, usecols=(0, 1))
    return table[:, 0], table[:, 1]


def real_one(name: str) -> dict:
    """Time in units of one swing (0.713 s for this spring). Every third reading of the first 4 swings; forecast over the next 4. The rest position is unknown too."""
    plans = load_json("c", SETTINGS)
    t, u = recording(name)
    t = (t - t[0]) / 0.713
    learn, ahead = t < 4, (t >= 4) & (t < 8)
    x, y = t[learn][::3], u[learn][::3]
    size = np.sqrt(np.mean((u[ahead] - u[ahead].mean()) ** 2))
    miss = lambda guess: float(np.sqrt(np.mean((guess - u[ahead]) ** 2)) / size)
    p = S.least_squares_fit(x, y, W_RANGE, D_MAX, offset=True)
    held = S.least_squares_fit(x, y, W_RANGE, D_MAX, offset=True, friction_from=0.0)     # the network cannot find negative friction either
    taught = P.fit(x, y, 8.0, P.Plan(**plans["taught"]), 0, MU0, K0, offset=True)
    plain = P.fit(x, y, 8.0, P.Plan(**plans["plain"]), 0, MU0, K0)
    left = u[learn] - S.solution(p, t[learn])
    return {"name": name.split("/")[-1], "readings": len(x), "least_squares": miss(S.solution(p, t[ahead])), "least_squares_friction_not_negative": miss(S.solution(held, t[ahead])), "taught": miss(taught.curve(t[ahead])), "plain": miss(plain.curve(t[ahead])),
            "neighbouring_errors_correlation": np.corrcoef(left[:-1], left[1:])[0, 1], "neighbouring_used_errors_correlation": np.corrcoef(left[::3][:-1], left[::3][1:])[0, 1],
            "mu": (S.constants(p)[0], taught.mu), "k": (S.constants(p)[1], taught.k)}


def real() -> None:
    save_json("c_real", side_by_side(real_one, [f"table3_repetitions/measurement_{k:02d}" for k in range(1, 16)]))


# ---- report

def paired(a, b, resampled) -> dict:
    """Median of a/b over the springs, and how often a is smaller."""
    a, b = np.asarray(a), np.asarray(b)
    return {"median_ratio": resampled(lambda r: np.median(a[r] / b[r])), "first_is_better": resampled(lambda r: np.mean(a[r] < b[r]))}


def report() -> None:
    springs, out = load_json("c_springs"), {"settings": load_json("c", SETTINGS), "kinds": {}}
    waves = load_json("c_rhythm")
    for kind in (*KINDS, "all"):
        rows = [r for r in springs if kind in ("all", r["kind"])]
        n = len(HELD)                                      # the three kinds of one seed share frequency, start and noise: draw them together
        seeds = np.array([[i for i, r in enumerate(rows) if r["seed"] == seed] for seed in HELD])
        together = lambda statistic: bootstrap(lambda q: statistic(seeds[q].ravel()), n)
        plain = np.array([[r["plain"][str(m)] for m in EXTRA] for r in rows])
        e = {m: np.array([r[m] for r in rows]) for m in ("least_squares", "taught", "taught_constants_solved")} | {"plain": plain[:, 0]}

        def worth(r):
            """Extra readings ahead that the plain network needs; its error falls, so the axis is turned round. log(1 + m) keeps m = 0."""
            return np.expm1(crossing(np.log1p(EXTRA), np.maximum.accumulate(-np.median(plain[r], axis=0)), -np.median(e["taught"][r])))

        other = {g: np.array([[r[g][str(m)] for m in EXTRA] for r in waves if kind in ("all", r["kind"])]) for g in ("smooth", "wave")}

        def worth_against(v):
            return together(lambda r: np.expm1(crossing(np.log1p(EXTRA), np.maximum.accumulate(-np.median(v[r], axis=0)), -np.median(e["taught"][r]))))

        entry = {"springs": len(rows), "median_error": {m: together(lambda r: np.median(v[r])) for m, v in e.items()},
                 "worst_tenth": {m: np.quantile(v, 0.9) for m, v in e.items()},
                 "plain_with_readings_ahead": {m: together(lambda r: np.median(plain[r, i])) for i, m in enumerate(EXTRA)},
                 "readings_replaced": together(worth), "readings_replaced_against": {g: worth_against(v) for g, v in other.items()},
                 "error_without_equation": {g: {m: together(lambda r: np.median(v[r, i])) for i, m in enumerate(EXTRA)} for g, v in other.items()},
                 "plain_over_taught": paired(e["plain"], e["taught"], together), "least_squares_over_taught": paired(e["least_squares"], e["taught"], together),
                 "k_error_percent": {m: together(lambda r: np.median([100 * (rows[i]["k"][m] / rows[i]["k"]["truth"] - 1) for i in r])) for m in ("least_squares", "taught")}}
        if kind == "right":
            entry["friction_error_percent"] = {m: together(lambda r: np.median([100 * (rows[i]["mu"][m] / rows[i]["mu"]["truth"] - 1) for i in r])) for m in ("least_squares", "taught")}
            entry["friction_miss_percent"] = {m: together(lambda r: np.median([100 * abs(rows[i]["mu"][m] / rows[i]["mu"]["truth"] - 1) for i in r])) for m in ("least_squares", "taught")}
        out["kinds"][kind] = entry

    draws = load_json("c_study")
    truth, n = np.array([4.0, 400.0]), len(draws)
    names = [k for k in draws[0] if k not in ("seed", "best_possible") and not k.endswith(("_curve", "_finished"))]
    miss = {m: np.array([d[m] for d in draws]) - truth for m in names}
    out["study"] = {"draws": n, "best_possible_spread": np.sqrt(np.mean(np.square([d["best_possible"] for d in draws]), axis=0)),
                    **{m: {"typical_error_mu": bootstrap(lambda r: np.sqrt(np.mean(v[r, 0] ** 2)), n), "typical_error_k": bootstrap(lambda r: np.sqrt(np.mean(v[r, 1] ** 2)), n),
                           "mean_error_mu": bootstrap(lambda r: v[r, 0].mean(), n), "mean_error_k": bootstrap(lambda r: v[r, 1].mean(), n),
                           "curve": np.median([d[f"{m}_curve"] for d in draws]),
                           "middle_error_over_least_squares": [bootstrap(lambda r: np.median(np.abs(v[r, q])) / np.median(np.abs(miss["least_squares"][r, q])), n) for q in (0, 1)],
                           "not_finished": int(sum(not d[f"{m}_finished"] for d in draws)) if m != "least_squares" else 0,
                           "closer_than_least_squares_in_both": np.mean(np.all(np.abs(v) < np.abs(miss["least_squares"]), axis=1)),
                           "error_mu_over_least_squares": bootstrap(lambda r: np.sqrt(np.mean(v[r, 0] ** 2) / np.mean(miss["least_squares"][r, 0] ** 2)), n),
                           "error_k_over_least_squares": bootstrap(lambda r: np.sqrt(np.mean(v[r, 1] ** 2) / np.mean(miss["least_squares"][r, 1] ** 2)), n)} for m, v in miss.items()}}
    real_rows = load_json("c_real")
    out["real"] = {"recordings": len(real_rows), "least_squares_better": int(sum(r["least_squares"] < r["taught"] for r in real_rows)),
                   "better_with_friction_not_negative": int(sum(r["least_squares_friction_not_negative"] < r["taught"] for r in real_rows)),
                   "median_error": {m: np.median([r[m] for r in real_rows]) for m in ("least_squares", "taught", "plain")},
                   "neighbouring_errors_correlation": np.median([r["neighbouring_errors_correlation"] for r in real_rows]),
                   "neighbouring_used_errors_correlation": np.median([r["neighbouring_used_errors_correlation"] for r in real_rows])}
    save_json("c", out)


def picture() -> None:
    """The curves of one spring for the figures: held-out spring 1000, the first one.
    The plain network is the one tuned with readings in the forecast window; tuned without them it forecasts almost a straight line."""
    plans, s, seed = load_json("c", SETTINGS), S.make("right", 1000), 1000
    t, y = S.readings(s, seed)
    end = 8 * 2 * np.pi / s.omega
    line = np.linspace(0, end, 600)
    p = S.least_squares_fit(t, y, W_RANGE, D_MAX)
    save_json("c_picture", {"seed": seed, "period": 2 * np.pi / s.omega, "readings": [t, y], "times": line, "truth": S.motion(s, line), "least_squares": S.solution(p, line),
                            "taught": network(plans["taught"], s, t, y, seed).curve(line), "plain": network(plans["plain_with_readings_ahead"], s, t, y, seed).curve(line)})


if __name__ == "__main__":
    {"dev": development, "run": held_out, "study": study, "real": real, "rhythm": rhythms, "report": report, "picture": picture}[sys.argv[1]]()
