"""Intervals by resampling, and the point where one curve reaches the height of another."""
from __future__ import annotations

import numpy as np


def bootstrap(statistic, n: int, draws: int = 2000, seed: int = 0, level: float = 0.95, block: int = 1) -> tuple[float, float, float]:
    """statistic(rows) on all rows, and its percentile interval. block > 1 resamples runs of neighbouring rows (circular)."""
    rng = np.random.default_rng(seed)
    pieces = -(-n // block)
    values = []
    for _ in range(draws):
        first = rng.integers(0, n, pieces)
        rows = ((first[:, None] + np.arange(block)) % n).ravel()[:n]
        values.append(statistic(rows))
    low, high = np.nanquantile(values, [(1 - level) / 2, (1 + level) / 2])
    return float(statistic(np.arange(n))), float(low), float(high)


def bootstrap_nested(statistic, n: int, repeats: int, draws: int = 1000, seed: int = 0, level: float = 0.95) -> tuple[float, float, float]:
    """statistic(rows, runs): test cases and training runs are both drawn again, because both would change in a new study."""
    rng = np.random.default_rng(seed)
    values = [statistic(rng.integers(0, n, n), rng.integers(0, repeats, repeats)) for _ in range(draws)]
    low, high = np.nanquantile(values, [(1 - level) / 2, (1 + level) / 2])
    return float(statistic(np.arange(n), np.arange(repeats))), float(low), float(high)


def crossing(x: np.ndarray, y: np.ndarray, target: float) -> float:
    """Smallest x at which the broken line through (x, y) reaches `target` from below; inf if never, x[0] if already there."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if y[0] >= target:
        return float(x[0])
    for k in range(1, len(x)):
        if y[k] >= target:
            return float(x[k - 1] + (target - y[k - 1]) / (y[k] - y[k - 1]) * (x[k] - x[k - 1]))
    return float("inf")
