"""A network taught by readings and by the equation of a damped spring.

Started from the public code of Ben Moseley, https://github.com/benmoseley/harmonic-oscillator-pinn (MIT licence, text in LICENSE-harmonic-oscillator-pinn.txt): the tanh
network t -> u, and the loss "mean square misfit to the readings + weight x mean square of u'' + mu u' + k u at even times".
Changed here: mu and k are unknown and learned; time and height are scaled; the derivatives are carried forward through the layers;
Levenberg-Marquardt in place of Adam, which brings fits of this size to their minimum; the window in which the equation holds can grow.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch.func import grad, vmap

torch.set_default_dtype(torch.float64)


class Plan(NamedTuple):
    weight: float          # of the equation; 0 means a network that never sees it
    first: float = 6.0     # size of the first weights: how fast a wave the network can draw from the start
    decay: float = 0.0     # penalty on the squared weights
    hidden: int = 24
    layers: int = 2
    steps: int = 300
    grow: bool = True      # the equation first holds where the readings are, then ever further
    points: int = 160


def begin(plan: Plan, seed: int, extra: int) -> torch.Tensor:
    """Weights as one flat vector, and `extra` unknown constants (all start at 0) at the end."""
    rng = np.random.default_rng([seed, 43])
    sizes = [1] + [plan.hidden] * plan.layers + [1]
    parts = []
    for k, (a, b) in enumerate(zip(sizes, sizes[1:])):
        W = rng.standard_normal((a, b)) / np.sqrt(a)
        shift = rng.uniform(-1, 1, b) * plan.first if k == 0 else np.zeros(b)
        parts += [(W * plan.first if k == 0 else W).ravel(), shift]
    return torch.tensor(np.concatenate([*parts, np.zeros(extra)]))


def with_derivatives(theta: torch.Tensor, x: torch.Tensor, plan: Plan) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """u, u', u'' at one time x. For a = tanh(z): a' = (1 - a^2) z' and a'' = (1 - a^2) z'' - 2 a (1 - a^2) z'^2."""
    sizes = [1] + [plan.hidden] * plan.layers + [1]
    a, da, dda = x.reshape(1), torch.ones(1), torch.zeros(1)
    start = 0
    for k, (m, n) in enumerate(zip(sizes, sizes[1:])):
        W = theta[start:start + m * n].reshape(m, n)
        b = theta[start + m * n:start + m * n + n]
        start += m * n + n
        z, dz, ddz = a @ W + b, da @ W, dda @ W
        if k == plan.layers:
            return z[0], dz[0], ddz[0]
        a = torch.tanh(z)
        slope = 1 - a * a
        da, dda = slope * dz, slope * ddz - 2 * a * slope * dz * dz


class Fit(NamedTuple):
    curve: callable        # times -> heights
    mu: float
    k: float
    offset: float
    loss: float


def fit(t: np.ndarray, y: np.ndarray, end: float, plan: Plan, seed: int, mu0: float, k0: float, offset: bool = False) -> Fit:
    """Fit on readings (t, y); the equation is asked for on [0, end]. mu = mu0 exp(p), k = k0 exp(q), so both stay positive."""
    height = float(np.sqrt(np.mean((y - y.mean()) ** 2)))
    half = end / 2                                         # x = t / half - 1 lies in [-1, 1]
    x_read, y_read = torch.tensor(t / half - 1), torch.tensor(y / height)
    x_law = torch.linspace(-1, 1, plan.points)
    theta = begin(plan, seed, 3)
    size = len(theta)

    def misfit(theta, x, y):
        return (with_derivatives(theta, x, plan)[0] - y) / np.sqrt(len(t))

    def law(theta, x):
        u, du, ddu = with_derivatives(theta, x, plan)
        mu, k = mu0 * torch.exp(theta[-3]), k0 * torch.exp(theta[-2])
        c = theta[-1] if offset else 0.0
        return (ddu / half**2 + mu * du / half + k * (u - c)) / k0 * np.sqrt(plan.weight / plan.points)

    def rows(theta, seen):
        r = [vmap(misfit, (None, 0, 0))(theta, x_read, y_read)]
        J = [vmap(grad(misfit), (None, 0, 0))(theta, x_read, y_read)]
        if plan.weight > 0:
            r.append(vmap(law, (None, 0))(theta, x_law[seen]))
            J.append(vmap(grad(law), (None, 0))(theta, x_law[seen]))
        return torch.cat(r), torch.cat(J)

    penalty = torch.full((size,), plan.decay)
    penalty[-3:] = 0.0
    reach_first = float(t[t <= t.max()].max()) / half - 1
    phases = np.linspace(reach_first, 1, 9) if plan.grow and plan.weight > 0 else [1.0]
    with torch.no_grad():
        for number, reach in enumerate(phases):
            seen = x_law <= reach + 1e-9
            steps = plan.steps if number == len(phases) - 1 else max(plan.steps // 10, 5)
            theta, loss = _levenberg_marquardt(lambda v: rows(v, seen), theta, penalty, steps)
    a, b, c = (float(v) for v in theta[-3:])

    def curve(times):
        x = torch.tensor(np.asarray(times) / half - 1)
        with torch.no_grad():
            return height * vmap(lambda s: with_derivatives(theta, s, plan)[0])(x).numpy()

    return Fit(curve, mu0 * np.exp(a), k0 * np.exp(b), c * height if offset else 0.0, loss)


def fit_from(guesses: list[tuple[float, float]], t, y, end: float, plan: Plan, seed: int, unit: float, bar: float = np.inf, more: int = 5) -> Fit:
    """Start from several first guesses (mu, k) and keep the fit with the lowest loss, as least squares searches a grid.
    `unit` divides the equation in every start, so that the losses can be compared.
    `bar` is the mean squared misfit of least squares. A finished fit cannot have a higher loss (docs/THEORY.md, fact 3), so a higher one is stuck
    and gets up to `more` rounds of new starts. The check uses no knowledge of the true constants."""
    height = float(np.mean((y - y.mean()) ** 2))
    best = None
    for extra in range(more + 1):
        for mu, k in guesses:
            f = fit(t, y, end, plan._replace(weight=plan.weight * (k / unit) ** 2), seed + 10_000 * extra, mu, k)
            best = f if best is None or f.loss < best.loss else best
        if best.loss <= bar / height * 1.001:
            break
    return best


def _levenberg_marquardt(rows, theta, penalty, steps: int, damping: float = 1e-2):
    """min |r(theta)|^2 + sum penalty theta^2. Fewer rows than weights, so each step solves a system with one line for each row:
    (J'J + E) s = g  with diagonal E  gives  s = E^-1 (g - J' (I + J E^-1 J')^-1 J E^-1 g)."""
    r, J = rows(theta)
    loss = float(r @ r + penalty @ theta**2)
    for _ in range(steps):
        g = J.T @ r + penalty * theta
        for _ in range(12):
            E = 1 / (penalty + damping)
            JE = J * E
            s = E * g - JE.T @ torch.linalg.solve(torch.eye(len(r)) + JE @ J.T, JE @ g)
            r_new, J_new = rows(theta - s)
            new = float(r_new @ r_new + penalty @ (theta - s) ** 2)
            if new < loss:
                break
            damping *= 4
        else:
            return theta, loss
        done = loss - new < 1e-10 * loss
        theta, r, J, loss, damping = theta - s, r_new, J_new, new, max(damping / 3, 1e-14)
        if done:
            break
    return theta, loss
