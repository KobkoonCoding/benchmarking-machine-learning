"""Gaussian-process forecasters without the equation of motion.

"smooth": neighbouring moments are alike.  "wave": the motion is some wave of unknown rhythm whose shape may change slowly.
Neither knows a law of motion or a constant. All settings are found by maximum likelihood, for each spring from its own readings.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


def covariance(kind: str, a: np.ndarray, b: np.ndarray, p: np.ndarray) -> np.ndarray:
    """p holds logarithms: variance, time over which the shape changes, noise, and for a wave its period."""
    gap = np.abs(a[:, None] - b[None])
    smooth = np.exp(p[0] - 0.5 * (gap / np.exp(p[1])) ** 2)
    return smooth if kind == "smooth" else smooth * np.cos(2 * np.pi * gap / np.exp(p[3]))


def _factor(kind: str, t: np.ndarray, p: np.ndarray):
    return cho_factor(covariance(kind, t, t, p) + (np.exp(2 * p[2]) + 1e-9) * np.eye(len(t)), lower=True)


def minus_log_likelihood(p: np.ndarray, kind: str, t: np.ndarray, y: np.ndarray) -> float:
    try:
        L = _factor(kind, t, p)
    except np.linalg.LinAlgError:
        return 1e9
    return 0.5 * float(y @ cho_solve(L, y)) + float(np.sum(np.log(np.diag(L[0])))) + 0.5 * len(t) * np.log(2 * np.pi)


def forecast(kind: str, t: np.ndarray, y: np.ndarray, ahead: np.ndarray, periods: tuple[float, float] = (0.7, 1.45)) -> np.ndarray:
    """Mean of the process at the times `ahead`. The period is searched over the same range as least squares searches its frequency."""
    size = np.log(np.var(y))
    if kind == "smooth":
        starts, limits = [[size, np.log(l), np.log(0.05)] for l in (0.15, 0.3, 0.6)], [(-12, 4), (-4, 5), (-5, 0)]
    else:
        starts = [[size, np.log(l), np.log(0.05), np.log(q)] for l in (2, 6) for q in np.geomspace(*periods, 7)]
        limits = [(-12, 4), (-4, 5), (-5, 0), tuple(np.log(periods))]
    best = min((minimize(minus_log_likelihood, s, (kind, t, y), method="L-BFGS-B", bounds=limits) for s in starts), key=lambda r: r.fun).x
    return covariance(kind, ahead, t, best) @ cho_solve(_factor(kind, t, best), y)
