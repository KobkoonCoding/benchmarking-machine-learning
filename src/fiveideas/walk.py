"""Walk-forward evaluation: learn on the past, forecast the next day, move on a year. Returns after costs, and tests for many series."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np

from .net import Net, one_hot
from .optim import Adam, batches


def standardised(train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    """Mean 0 and spread 1 by the training rows; missing values become the training mean."""
    mean, spread = np.nanmean(train, axis=0), np.nanstd(train, axis=0) + 1e-6
    return [np.nan_to_num((x - mean) / spread) for x in (train, *others)]


def net_probability(X, up, Z, *, hidden=(32, 16), epochs=3, rate=2e-3, decay=1e-4, batch=2000, seeds=(0,)) -> np.ndarray:
    """Chance of a rise tomorrow by the network of net.py. Averages the networks of several seeds."""
    X, Z = standardised(X, Z)
    T, total = one_hot(up.astype(int), 2).astype(np.float32), 0.0
    net = Net((X.shape[1], *hidden, 2))
    for seed in seeds:
        rng, rule = np.random.default_rng([seed, 5]), Adam(rate)
        theta = net.start(seed).astype(np.float32)
        state, step, steps = rule.begin(theta), 0, epochs * -(-len(X) // batch)
        for _ in range(epochs):
            for rows in batches(len(X), batch, rng):
                grad = net.loss_and_gradient(theta, X[rows], T[rows])[1] + np.float32(decay) * theta
                theta, state = rule.step(theta, state, grad, np.float32(rate * 0.5 * (1 + np.cos(np.pi * step / steps))))
                step += 1
        total = total + np.concatenate([net.probabilities(theta, Z[i:i + 100_000])[:, 1] for i in range(0, len(Z), 100_000)])
    return total / len(seeds)


def tree_probability(X, up, Z, *, trees=100, leaves=15, rate=0.03, smallest=2000, threads=1) -> np.ndarray:
    model = lgb.LGBMClassifier(n_estimators=trees, num_leaves=leaves, learning_rate=rate, min_child_samples=smallest, subsample=0.5, subsample_freq=1,
                               colsample_bytree=0.7, reg_lambda=10, random_state=0, n_jobs=threads, verbose=-1)
    return model.fit(X, up).predict_proba(Z)[:, 1]


MODELS = {"net": net_probability, "trees": tree_probability}


def forward(F: np.ndarray, next_return: np.ndarray, member: np.ndarray, years: np.ndarray, test_year: int, model: str, window: int, settings: dict) -> tuple[np.ndarray, float]:
    """Probabilities for the member stocks of one year, learned on the `window` years before it, and the share of rises in those years.
    The last training row is the last but one day before the year begins, so that its answer is already known."""
    usable = member & np.isfinite(next_return) & np.isfinite(F[:, :, 0])
    past = np.flatnonzero((years >= test_year - window) & (years < test_year))[:-1]
    now = np.flatnonzero(years == test_year)
    train, test = usable[past], member[now] & np.isfinite(F[now][:, :, 0])
    up = next_return[past][train] > 0
    p = np.full(test.shape, np.nan, dtype=np.float32)
    p[test] = MODELS[model](F[past][train], up, F[now][test], **settings)
    return p, float(up.mean())


# ---- the money

def positions(p: np.ndarray, member: np.ndarray, rule: str) -> np.ndarray:
    """Share of the money in each stock, in the row of the day on which it is decided.
    all: every member. up: a member's share only if a rise is more likely than not. best: the fifth with the highest chance."""
    known = member & np.isfinite(p)
    count = np.maximum(known.sum(axis=1, keepdims=True), 1)
    if rule == "all":
        return known / count
    if rule == "up":
        return (known & (p > 0.5)) / count
    order = np.where(known, -p, np.inf).argsort(axis=1, kind="stable").argsort(axis=1)
    fifth = np.maximum(count // 5, 1)
    return (known & (order < fifth)) / fifth


def daily_money(w: np.ndarray, next_return: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gross return of each day, and the share of the money traded to get there (buying and selling both count)."""
    gross = np.nansum(w * np.nan_to_num(next_return), axis=1)
    return gross, np.abs(np.diff(w, axis=0, prepend=np.zeros((1, w.shape[1])))).sum(axis=1)


def hold_through(next_return: np.ndarray, member: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Buy and hold: equal shares of the money at the start of each year, then no trade until the year ends. A stock that stops trading stays as cash."""
    out = np.zeros(len(years))
    for year in np.unique(years):
        rows = np.flatnonzero(years == year)
        worth = np.cumprod(1 + np.nan_to_num(next_return[rows][:, member[rows[0]]]), axis=0).mean(axis=1)
        out[rows] = worth / np.concatenate([[1.0], worth[:-1]]) - 1
    return out


def even_cost(gross, traded, base_gross, base_traded, exposure: float) -> float:
    """Cost for each side at which the strategy earns the same as `exposure` times the base."""
    return float((gross.mean() - exposure * base_gross.mean()) / (traded.mean() - exposure * base_traded.mean()))


# ---- tests for many stocks

def mean_and_error(D: np.ndarray, lag: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Mean of each column and its standard error with Newey-West weights (0 for a column that never differs). NaN: no guess on that day."""
    n = np.isfinite(D).sum(axis=0)
    mean = np.nanmean(D, axis=0)
    E = np.nan_to_num(D - mean)
    var = np.sum(E * E, axis=0)
    for k in range(1, lag + 1):
        var = var + 2 * (1 - k / (lag + 1)) * np.sum(E[k:] * E[:-k], axis=0)
    return mean, np.sqrt(np.maximum(var, 0)) / n


def holm(p: np.ndarray, level: float = 0.05) -> np.ndarray:
    order = np.argsort(p)
    passed = np.zeros(len(p), dtype=bool)
    for k, i in enumerate(order):
        if p[i] > level / (len(p) - k):
            break
        passed[i] = True
    return passed


def largest_by_luck(D: np.ndarray, draws: int, block: int, rng: np.random.Generator, level: float = 0.05) -> float:
    """The height that the largest mean/error of all columns passes with chance `level` when no column has a real edge.
    Whole blocks of days are drawn for all columns together, so that stocks keep moving together."""
    mean, error = mean_and_error(D)
    D, mean, error = D[:, error > 0], mean[error > 0], error[error > 0]
    days, n = len(D), np.isfinite(D).sum(axis=0)
    E = np.nan_to_num(D - mean)
    running = np.vstack([np.zeros((1, E.shape[1])), np.cumsum(np.vstack([E, E[:block]]), axis=0)])
    blocks = running[block:block + days] - running[:days]  # sum over the block that starts on each day
    top = [np.max(blocks[rng.integers(0, days, days // block)].sum(axis=0) / n / error) for _ in range(draws)]
    return float(np.quantile(top, 1 - level))
