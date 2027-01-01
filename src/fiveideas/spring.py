"""Damped springs: three kinds of truth, and the direct answer, least squares on the exact solution."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.optimize import least_squares

LEARN, AHEAD, READINGS, NOISE = 4.0, 4.0, 40, 0.05   # periods with readings, periods to forecast, readings, noise / first swing


class Spring(NamedTuple):
    kind: str            # "right", "square" (drag grows with the square of the speed) or "dry" (constant friction)
    omega: float         # frequency without friction
    strength: float      # share of friction, see `make`
    swing: float
    phase: float


def make(kind: str, seed: int) -> Spring:
    """omega within 25% of one swing for each unit of time; friction so that every kind loses a similar share of its swing at first."""
    rng = np.random.default_rng([seed, 41])
    omega, zeta, phase = 2 * np.pi * rng.uniform(0.8, 1.25), rng.uniform(0.01, 0.05), rng.uniform(0, 2 * np.pi)
    strength = {"right": zeta, "square": 3 * np.pi * zeta / 4, "dry": rng.uniform(0.03, 0.11) / 4}[kind]
    return Spring(kind, omega, strength, 1.0, phase)


def motion(s: Spring, t: np.ndarray) -> np.ndarray:
    """Exact for "right" and "dry", fourth-order Runge-Kutta for "square". Starts at u = swing cos(phase), u' = -swing omega sin(phase)."""
    u0, v0 = s.swing * np.cos(s.phase), -s.swing * s.omega * np.sin(s.phase)
    if s.kind == "right":
        delta = s.strength * s.omega
        w = np.sqrt(s.omega**2 - delta**2)
        return np.exp(-delta * t) * (u0 * np.cos(w * t) + (v0 + delta * u0) / w * np.sin(w * t))
    return _dry(s, t, u0, v0) if s.kind == "dry" else _square(s, t, u0, v0)


def _dry(s: Spring, t: np.ndarray, u0: float, v0: float) -> np.ndarray:
    """u'' + w^2 u + f sign(u') = 0: between two turning points a pure swing around -+ f/w^2. It rests when a turning point lies within f/w^2."""
    shift = s.strength * s.swing                      # f / w^2
    out, begin, u, v = np.empty_like(t), 0.0, u0, v0
    direction = np.sign(v0) if v0 != 0 else -np.sign(u0)
    while True:
        middle = -direction * shift
        size, angle = np.hypot(u - middle, v / s.omega), np.arctan2(-v / s.omega, u - middle)   # u = middle + size cos(w tau + angle)
        turn = 0.0 if direction > 0 else np.pi          # the next turning point has this angle
        length = ((turn - angle) % (2 * np.pi)) / s.omega or 2 * np.pi / s.omega
        here = (t >= begin) & (t < begin + length)
        out[here] = middle + size * np.cos(s.omega * (t[here] - begin) + angle)
        begin, u, v, direction = begin + length, middle + direction * size, 0.0, -direction
        if abs(u) <= shift or begin > t.max():
            out[t >= begin] = u
            return out


def _square(s: Spring, t: np.ndarray, u0: float, v0: float, dt: float = 1e-3) -> np.ndarray:
    """u'' + c |u'| u' + w^2 u = 0."""
    def slope(y):
        return np.array([y[1], -s.strength / s.swing * abs(y[1]) * y[1] - s.omega**2 * y[0]])
    grid = np.arange(0, t.max() + 2 * dt, dt)
    y, path = np.array([u0, v0]), np.empty((len(grid), 2))
    for k in range(len(grid)):
        path[k] = y
        a = slope(y)
        b = slope(y + dt / 2 * a)
        c = slope(y + dt / 2 * b)
        y = y + dt / 6 * (a + 2 * b + 2 * c + slope(y + dt * c))
    k = np.minimum((t / dt).astype(int), len(grid) - 2)
    r = t / dt - k                                      # cubic Hermite between two steps
    p, q = path[k], path[k + 1]
    return ((1 + 2 * r) * (1 - r) ** 2 * p[:, 0] + r * (1 - r) ** 2 * dt * p[:, 1] + r**2 * (3 - 2 * r) * q[:, 0] + r**2 * (r - 1) * dt * q[:, 1])


def readings(s: Spring, seed: int, extra: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Noisy readings at even times over the learning window; `extra` more, evenly spread over the forecast window."""
    period = 2 * np.pi / s.omega
    t = np.arange(READINGS) * LEARN * period / READINGS
    if extra:
        t = np.concatenate([t, (LEARN + (np.arange(extra) + 0.5) * AHEAD / extra) * period])
    rng = np.random.default_rng([seed, 42])
    first = rng.standard_normal(READINGS)
    return t, motion(s, t) + NOISE * s.swing * np.concatenate([first, rng.standard_normal(extra)])


def forecast_times(s: Spring, points: int = 400) -> np.ndarray:
    return (LEARN + (np.arange(points) + 0.5) / points * AHEAD) * 2 * np.pi / s.omega


def relative_error(guess: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean((guess - truth) ** 2) / np.mean(truth**2)))


# ---- least squares on the exact solution u = c + e^(-d t) (A cos w t + B sin w t)

def _basis(t: np.ndarray, d: float, w: float, offset: bool) -> np.ndarray:
    fall = np.exp(-d * t)
    return np.stack([fall * np.cos(w * t), fall * np.sin(w * t)] + ([np.ones_like(t)] if offset else []), axis=1)


def solution(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    """p = (d, w, A, B) or (d, w, A, B, c)."""
    return _basis(t, p[0], p[1], len(p) == 5) @ p[2:]


def least_squares_fit(t: np.ndarray, y: np.ndarray, w_range: tuple[float, float], d_max: float, offset: bool = False, friction_from: float = -np.inf) -> np.ndarray:
    """A, B (and c) are linear: solve them for each (d, w) on a grid, then polish all of them from the best cell."""
    def left_over(d, w):
        M = _basis(t, d, w, offset)
        c = np.linalg.lstsq(M, y, rcond=None)[0]
        return np.sum((y - M @ c) ** 2), c
    cells = [(left_over(d, w)[0], d, w) for d in np.linspace(0, d_max, 7) for w in np.linspace(*w_range, 160)]
    _, d, w = min(cells)
    start = np.concatenate([[d, w], left_over(d, w)[1]])
    if np.isfinite(friction_from):
        low = np.full(len(start), -np.inf)
        low[0] = friction_from
        return least_squares(lambda p: solution(p, t) - y, np.maximum(start, low + 1e-9), bounds=(low, np.inf), xtol=1e-12, ftol=1e-12, gtol=1e-12).x
    return least_squares(lambda p: solution(p, t) - y, start, method="lm", xtol=1e-13, ftol=1e-13, gtol=1e-13).x


def constants(p: np.ndarray) -> tuple[float, float]:
    """(mu, k) of u'' + mu u' + k u = 0."""
    return 2 * p[0], p[1] ** 2 + p[0] ** 2


def best_possible_spread(p: np.ndarray, t: np.ndarray, noise: float) -> tuple[float, float]:
    """Cramer-Rao: smallest standard deviation of any unbiased estimate of mu and k, for independent Gaussian noise."""
    d, w, A, B = p[:4]
    fall, c, s = np.exp(-d * t), np.cos(w * t), np.sin(w * t)
    u = fall * (A * c + B * s)
    J = np.stack([-t * u, t * fall * (B * c - A * s), fall * c, fall * s], axis=1)
    C = noise**2 * np.linalg.inv(J.T @ J)
    G = np.array([[2, 0, 0, 0], [2 * d, 2 * w, 0, 0]])
    return tuple(np.sqrt(np.diag(G @ C @ G.T)))
