"""Part E: up or down tomorrow? Usage: part_e.py dev|run|leak|report"""
from __future__ import annotations

import sys
from functools import lru_cache

import numpy as np
from scipy.stats import norm

from fiveideas import stocks, walk
from fiveideas.common import RESULTS, ROOT, SETTINGS, load_json, save_json, side_by_side, stock_prices
from fiveideas.stats import bootstrap

DEV_YEARS, HELD_YEARS = range(2003, 2013), range(2013, 2024)
BLOCK, COST = 20, 5e-4
MARKETS = ("stocks", "industries") if stock_prices() else ("industries",)
GUESSES = ROOT / "data" / "models"
GRID = {
    "net": [{"window": w, "epochs": e, "decay": d, "hidden": [32, 16]} for w in (5, 10) for e in (2, 6) for d in (1e-4, 1e-2)],
    "trees": [{"window": w, "trees": t, "leaves": l} for w in (5, 10) for t in (50, 200) for l in (7, 31)]}


@lru_cache(maxsize=1)
def market(which: str):
    p = stocks.stock_panel() if which == "stocks" else stocks.industry_panel()
    cache = ROOT / "data" / "cache" / f"features_{which}.npy"
    if not cache.exists():
        np.save(cache, stocks.features(p)[0])
    return p, np.load(cache, mmap_mode="r"), stocks.tomorrow(p), stocks.years_of(p.days)


def one_year(job) -> tuple[np.ndarray, float]:
    which, model, settings, year = job
    p, F, nxt, years = market(which)
    s = {k: v for k, v in settings.items() if k != "window"}
    first = np.flatnonzero(years >= year - settings["window"])[0]
    last = np.flatnonzero(years == year)[-1] + 1
    piece = slice(first, last)                                    # only the years this step needs
    return walk.forward(np.asarray(F[piece]), nxt[piece], p.member[piece], years[piece], year, model, settings["window"], s)


def log_loss(p, up) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(np.where(up, np.log(p), np.log(1 - p))))


def development() -> None:
    """2003 to 2012, one step for each year. Chosen by log loss."""
    market("stocks")
    jobs = [("stocks", m, s, y) for m, grid in GRID.items() for s in grid for y in DEV_YEARS]
    found = side_by_side(one_year, jobs)
    p, _, nxt, years = market("stocks")
    table = {}
    for i in range(0, len(jobs), len(DEV_YEARS)):
        _, model, s, _ = jobs[i]
        q = np.vstack([f[0] for f in found[i:i + len(DEV_YEARS)]])
        real = np.vstack([nxt[years == y] for y in DEV_YEARS])
        ok = np.isfinite(q) & np.isfinite(real)
        table.setdefault(model, []).append({**s, "log_loss": log_loss(q[ok], real[ok] > 0), "accuracy": np.mean((q[ok] > 0.5) == (real[ok] > 0)), "always_up": np.mean(real[ok] > 0)})
    save_json("dev_e", {m: sorted(t, key=lambda r: r["log_loss"]) for m, t in table.items()})
    keep = ("window", "epochs", "decay", "hidden", "trees", "leaves")
    save_json("e", {"chosen_on": "US stocks, test years 2003 to 2012, log loss",
                    **{m: {k: v for k, v in min(t, key=lambda r: r["log_loss"]).items() if k in keep} for m, t in table.items()}}, SETTINGS)


def held_out() -> None:
    s = load_json("e", SETTINGS)
    jobs = [(which, m, {**s[m], "seeds": [0, 1, 2]} if m == "net" else s[m], y) for which in MARKETS for m in ("net", "trees") for y in HELD_YEARS]
    for which in MARKETS:
        market(which)
    found = side_by_side(one_year, jobs)
    GUESSES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(GUESSES / "e_guesses.npz", **{f"{w}_{m}_{y}": f[0] for (w, m, _, y), f in zip(jobs, found)}, **{f"{w}_{m}_{y}_share": f[1] for (w, m, _, y), f in zip(jobs, found)})


LARGE = {"trees": 600, "leaves": 255, "smallest": 20, "rate": 0.05, "threads": 4}


def leak_one(job) -> dict:
    """Train on 80% and test on 20% of the held-out years, split by single stock-days (leaking) or by whole days."""
    kind, model = job
    p, F, nxt, years = market("stocks")
    rows = np.flatnonzero(np.isin(years, HELD_YEARS))
    s = LARGE if model == "large_trees" else {k: v for k, v in load_json("e", SETTINGS)[model].items() if k != "window"}
    X, real = np.asarray(F[rows[0]:rows[-1] + 1]), nxt[rows]
    ok = p.member[rows] & np.isfinite(real) & np.isfinite(X[:, :, 0])
    rng = np.random.default_rng(8)
    test = (rng.random(ok.shape) < 0.2) if kind == "stock_days" else np.repeat(rng.random((len(rows), 1)) < 0.2, ok.shape[1], axis=1)
    q = walk.MODELS["trees" if model == "large_trees" else model](X[ok & ~test], real[ok & ~test] > 0, X[ok & test], **s)
    up = real[ok & test] > 0
    return {"split": kind, "model": model, "accuracy": np.mean((q > 0.5) == up), "always_up": np.mean(up), "tested": len(up)}


def leak() -> None:
    found = side_by_side(leak_one, [(k, m) for k in ("stock_days", "whole_days") for m in ("net", "trees")])
    save_json("e_leak", found + [leak_one((k, "large_trees")) for k in ("stock_days", "whole_days")])


# ---- report

def yearly(gross) -> dict:
    return {"return_per_year": np.mean(gross) * 252, "return_per_risk": np.mean(gross) / np.std(gross) * np.sqrt(252), "one_dollar_becomes": np.prod(1 + gross)}


def examine(which: str, model: str, z) -> tuple[dict, dict, np.ndarray]:
    p, _, nxt, years = market(which)
    held = np.isin(years, HELD_YEARS)
    q = np.vstack([z[f"{which}_{model}_{y}"] for y in HELD_YEARS])
    base_rate = np.concatenate([np.full(np.sum(years == y), float(z[f"{which}_{model}_{y}_share"])) for y in HELD_YEARS])
    real, member = nxt[held], p.member[held]
    ok = np.isfinite(q) & np.isfinite(real)
    up = real > 0
    right = np.where(ok, (q > 0.5) == up, np.nan)
    better = np.where(ok, right - up, np.nan)                      # +1, 0 or -1 against "always up"
    days = np.flatnonzero(ok.any(axis=1))
    per_day, per_day_right, per_day_up = (np.nanmean(v[days], axis=1) for v in (better, right, np.where(ok, up, np.nan)))
    q1 = np.clip(q, 1e-6, 1 - 1e-6)
    b = base_rate[:, None]
    information = np.nanmean(np.where(ok, np.where(up, np.log(q1 / b), np.log((1 - q1) / (1 - b))), np.nan)[days], axis=1)
    n = len(days)
    out = {"stocks": int(ok.any(axis=0).sum()), "days": n, "guesses": int(ok.sum()), "says_up": np.mean(q[ok] > 0.5),
           "accuracy": bootstrap(lambda r: per_day_right[r].mean(), n, block=BLOCK), "always_up": bootstrap(lambda r: per_day_up[r].mean(), n, block=BLOCK),
           "better_than_always_up": bootstrap(lambda r: per_day[r].mean(), n, block=BLOCK), "log_loss_gain_over_base_rate": bootstrap(lambda r: information[r].mean(), n, block=BLOCK)}
    early = np.flatnonzero(years[held][days] <= 2019)                # before the first series ends
    out["better_than_always_up_until_2019"] = bootstrap(lambda r: per_day[early[r]].mean(), len(early), block=BLOCK)
    money, course = {}, {}
    w_all = walk.positions(np.where(ok | np.isfinite(q), q, np.nan), member, "all")
    returns = {"same_close": real}
    if p.gap is not None:
        opening, dropped = stocks.opening_to_opening(p)
        returns["next_opening"], out["wrong_openings_dropped"] = opening[held], dropped
    for when, value in returns.items():
        base, base_traded = walk.daily_money(w_all, value)
        hold = walk.hold_through(value, member, years[held])
        hold[np.flatnonzero(np.diff(years[held], prepend=0))] -= 2 * COST          # at most everything is sold and bought anew once a year
        money[when] = {"buy_and_hold": yearly(hold), "equal_shares_every_day": yearly(base - COST * base_traded)}
        if when == "same_close":
            course["buy_and_hold"] = hold
        for rule in ("up", "best"):
            w = walk.positions(q, member, rule)
            gross, traded = walk.daily_money(w, value)
            share = w.sum() / w_all.sum()
            net = gross - COST * traded
            money[when][rule] = {
                "before_costs": yearly(gross), "after_costs": yearly(net), "money_invested": share, "traded_each_day": traded.mean(),
                "even_cost_basis_points": bootstrap(lambda r: 1e4 * walk.even_cost(gross[r], traded[r], base[r], base_traded[r], share), len(gross), block=BLOCK),
                "after_costs_minus_same_share_of_equal_shares_per_year": bootstrap(lambda r: 252 * (net[r] - share * (base - COST * base_traded)[r]).mean(), len(gross), block=BLOCK)}
            if when == "same_close":
                course[f"{rule}_{model}"], course[f"{rule}_{model}_free"] = net, gross
    return out | {"money": money}, course, better


def opening_gap() -> dict:
    """The rule 'it closes higher than yesterday if it opened higher', which needs no model."""
    p, _, _, years = market("stocks")
    held = np.isin(years, HELD_YEARS)
    g, r, ok = p.gap[held], p.ret[held], p.member[held]
    ok = ok & np.isfinite(g) & np.isfinite(r) & (g != 0)
    return {"accuracy": np.mean((g[ok] > 0) == (r[ok] > 0)), "always_up": np.mean(r[ok] > 0), "cases": int(ok.sum())}


def report() -> None:
    z = np.load(GUESSES / "e_guesses.npz", allow_pickle=False)
    out, courses, family = {"settings": load_json("e", SETTINGS)}, {}, {}
    for which in MARKETS:
        out[which] = {}
        for model in ("net", "trees"):
            out[which][model], course, family[which, model] = examine(which, model, z)
            courses |= {f"{which}_{k}": v for k, v in course.items()}
        both = np.hstack([family[which, m] for m in ("net", "trees")])
        both = both[:, np.isfinite(both).sum(axis=0) >= 500]
        mean, error = walk.mean_and_error(both)
        t = np.where(error > 0, mean / np.maximum(error, 1e-12), 0)
        p = norm.sf(t)
        bar = walk.largest_by_luck(both, 2000, BLOCK, np.random.default_rng(0))
        out[which]["many_tests"] = {"tests": both.shape[1], "pass_5_percent_uncorrected": int((p < 0.05).sum()), "expected_by_luck": 0.05 * both.shape[1],
                                    "pass_after_holm": int(walk.holm(p).sum()), "largest_t": t.max(), "luck_reaches": bar, "pass_after_block_bootstrap": int((t > bar).sum())}
    out["coin"] = 0.5
    if "stocks" in MARKETS:
        out["opening_gap_rule"] = opening_gap()
        out["leak"] = load_json("e_leak")
    save_json("e", out)
    np.savez_compressed(RESULTS / "e_money.npz", **{k: v.astype("f4") for k, v in courses.items()})


if __name__ == "__main__":
    {"dev": development, "run": held_out, "leak": leak, "report": report}[sys.argv[1]]()
