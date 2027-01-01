"""Loss surfaces: planes of a path, filter normalisation (Li and others 2018), and tests against the exact Hessian."""
from __future__ import annotations

import numpy as np

from .net import Net


def path_plane(path: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Best plane of a path (rows are weights): two orthonormal directions, positions seen from the last point, share of variance of all components."""
    centred = path - path.mean(axis=0)
    values, U = np.linalg.eigh(centred @ centred.T)  # one row and column for each saved point: small, although the weights are many
    values, U = np.maximum(values[::-1], 0), U[:, ::-1]
    plane = np.linalg.qr(centred.T @ U[:, :2])[0].T
    return plane, (path - path[-1]) @ plane.T, values / values.sum()


def random_walk_shares(components: int) -> np.ndarray:
    """Share of variance in each principal component of a long random walk: 6/(pi^2 k^2) (Antognini and Sohl-Dickstein 2018, eq. 12)."""
    return 6 / (np.pi * np.arange(1, components + 1)) ** 2


def neurons(net: Net) -> list[np.ndarray]:
    """Indices of the incoming weights of every neuron: the 'filters' of a fully connected network."""
    groups = []
    for w, _, (a, b) in net.slices:
        block = np.arange(w.start, w.stop).reshape(a, b)
        groups += [block[:, j] for j in range(b)]
    return groups


def filter_direction(net: Net, theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random direction; each neuron's part gets the length of that neuron's own weights. Biases stay fixed, as in Li and others."""
    d = np.zeros_like(theta)
    for g in neurons(net):
        r = rng.standard_normal(len(g))
        d[g] = r * np.linalg.norm(theta[g]) / np.linalg.norm(r)
    return d


def expected_curvature(net: Net, theta: np.ndarray, H: np.ndarray) -> float:
    """Mean of d'Hd over filter-normalised d. Parts of different neurons are independent with mean zero, and
    E[d_f d_f'] = |theta_f|^2 / n_f I, so the mean is sum_f |theta_f|^2 trace(H_ff) / n_f."""
    diagonal = np.diag(H)
    return float(sum(np.sum(theta[g] ** 2) * diagonal[g].mean() for g in neurons(net)))


def seen_in_plane(H: np.ndarray, d1: np.ndarray, d2: np.ndarray) -> float:
    """Smallest curvature inside the plane of d1 and d2, each scaled to its own length; negative means the picture shows a way down."""
    D = np.stack([d1, d2])
    return float(np.linalg.eigvalsh(D @ H @ D.T)[0])


def heights(net: Net, centre: np.ndarray, plane: np.ndarray, xs: np.ndarray, ys: np.ndarray, X, T) -> np.ndarray:
    """Loss on a grid of the plane: rows follow ys, columns follow xs."""
    return np.array([[net.loss(centre + x * plane[0] + y * plane[1], X, T) for x in xs] for y in ys])
