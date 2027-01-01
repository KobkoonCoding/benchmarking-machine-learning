"""Likelihood of a picture under an autoencoder: a tighter bound for any code, and the integral over the plane for a code of two numbers."""
from __future__ import annotations

import numpy as np

from .vae import Autoencoder


def log_mean_exp(a: np.ndarray, axis: int = 0) -> np.ndarray:
    top = a.max(axis=axis, keepdims=True)
    return np.squeeze(top, axis) + np.log(np.mean(np.exp(a - top), axis=axis))


def log_sum_exp(a: np.ndarray, axis: int = 0) -> np.ndarray:
    return log_mean_exp(a, axis) + np.log(a.shape[axis])


def importance_bound(model: Autoencoder, theta: np.ndarray, X: np.ndarray, rng: np.random.Generator, samples: int = 500) -> np.ndarray:
    """log mean_j p(x | z_j) p(z_j) / q(z_j | x), z_j ~ q (Burda and others 2016): between the training bound and log p(x)."""
    m, l = (a.astype(np.float64) for a in model.encode(theta, X))
    g = float(theta[-1])
    terms = np.empty((samples, len(X)))
    for j in range(samples):
        e = rng.standard_normal(m.shape)
        z = m + np.exp(0.5 * l) * e
        square = np.sum((model.decode(theta, z.astype(theta.dtype)) - X).astype(np.float64) ** 2, axis=1)
        terms[j] = -0.5 * model.pixels * (np.log(2 * np.pi) + g) - square / (2 * np.exp(g)) + 0.5 * np.sum(e * e + l - z * z, axis=1)
    return log_mean_exp(terms)


def plane_integral(model: Autoencoder, theta: np.ndarray, X: np.ndarray, spacing: float = 0.02, reach: float = 4.5, chunk: int = 1024) -> np.ndarray:
    """log of the integral of p(x | z) p(z) over a square grid of codes (midpoint rule). Only for two numbers."""
    if model.code != 2:
        raise ValueError("the plane has two axes")
    line = np.arange(-reach + spacing / 2, reach, spacing)
    grid = np.stack(np.meshgrid(line, line), axis=-1).reshape(-1, 2)
    g = float(theta[-1])
    sizes = np.sum(X.astype(np.float64) ** 2, axis=1)
    total = np.full(len(X), -np.inf)
    for i in range(0, len(grid), chunk):
        z = grid[i:i + chunk]
        F = model.decode(theta, z.astype(theta.dtype)).astype(np.float64)
        square = np.sum(F * F, axis=1)[:, None] - 2 * F @ X.T.astype(np.float64) + sizes
        terms = -square / (2 * np.exp(g)) - 0.5 * np.sum(z * z, axis=1)[:, None]
        total = np.logaddexp(total, log_sum_exp(terms))
    return total - 0.5 * model.pixels * (np.log(2 * np.pi) + g) - np.log(2 * np.pi) + 2 * np.log(spacing)


def peak_integral(model: Autoencoder, theta: np.ndarray, X: np.ndarray, peaks: int = 4, side: int = 25, width: float = 5.0, spacing: float = 0.03, reach: float = 4.5) -> np.ndarray:
    """The same integral, accurate also where a picture pins its code down to a thousandth, too fine for a plain grid.

    1. A plain grid finds the best starting points for each picture, at least 0.15 apart. The encoder's own answer is one more start.
    2. Gauss-Newton steps climb from each to its peak. Peaks that coincide are counted once.
    3. Around each peak the integrand is summed on a small grid measured in the peak's own standard deviations.
    Mass far from all peaks is left out, so the value is, if anything, too low."""
    if model.code != 2:
        raise ValueError("the plane has two axes")
    theta = theta.astype(np.float64)
    g = float(theta[-1])
    X = X.astype(np.float64)
    line = np.arange(-reach, reach + spacing / 2, spacing)
    grid = np.stack(np.meshgrid(line, line), axis=-1).reshape(-1, 2)
    F = np.concatenate([model.decode(theta, grid[i:i + 4096]).astype(np.float32) for i in range(0, len(grid), 4096)])
    size = np.sum(F * F, axis=1)
    own = model.encode(theta, X)[0]
    steps = np.stack(np.meshgrid(*[np.linspace(-width, width, side)] * 2), axis=-1).reshape(-1, 2)
    cell = (2 * width / (side - 1)) ** 2

    def height(z, x):
        return -np.sum((model.decode(theta, z) - x) ** 2, axis=1) / (2 * np.exp(g)) - 0.5 * np.sum(z * z, axis=1)

    def shape(z, x):
        """Gradient of the height and the Gauss-Newton curvature at z, from central differences of the decoder."""
        e = 1e-5
        f = model.decode(theta, np.array([z, z + [e, 0], z - [e, 0], z + [0, e], z - [0, e]]))
        J = np.stack([(f[1] - f[2]) / (2 * e), (f[3] - f[4]) / (2 * e)], axis=1)
        return J.T @ (x - f[0]) / np.exp(g) - z, J.T @ J / np.exp(g) + np.eye(2)

    def climb(z, x):
        here, damping = height(z[None], x)[0], 1e-3
        for _ in range(40):
            slope, curve = shape(z, x)
            new = z + np.linalg.solve(curve + damping * np.diag(np.diag(curve)), slope)
            there = height(new[None], x)[0]
            if there > here:
                gain, z, here, damping = there - here, new, there, damping / 4
                if gain < 1e-6:
                    break
            else:
                damping *= 8
                if damping > 1e8:
                    break
        return z

    out = np.empty(len(X))
    for i, x in enumerate(X):
        rough = (2 * F @ x.astype(np.float32) - size) / (2 * np.exp(g)) - 0.5 * np.sum(grid * grid, axis=1)
        starts = [own[i]]
        for _ in range(peaks):
            best = grid[np.argmax(rough)]
            starts.append(best)
            rough = np.where(np.sum((grid - best) ** 2, axis=1) < 0.15**2, -np.inf, rough)
        tops, found = [], []
        for z in (climb(np.array(q, dtype=np.float64), x) for q in starts):
            curve = shape(z, x)[1]
            if any((z - t) @ curve @ (z - t) < (2 * width) ** 2 for t in tops):
                continue
            tops.append(z)
            to_z = np.linalg.inv(np.linalg.cholesky(curve))                # rows: one standard deviation along each axis
            found.append(log_sum_exp(height(z + steps @ to_z, x)) + np.log(cell) + np.linalg.slogdet(to_z)[1])
        out[i] = log_sum_exp(np.array(found)) - 0.5 * model.pixels * (np.log(2 * np.pi) + g) - np.log(2 * np.pi)
    return out
