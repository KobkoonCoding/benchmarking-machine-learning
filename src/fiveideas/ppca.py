"""Probabilistic PCA (Tipping and Bishop 1999): x = mean + W z + noise, z ~ N(0, I), noise ~ N(0, s2 I). Fit and likelihood are exact."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Spectrum(NamedTuple):
    mean: np.ndarray
    values: np.ndarray   # variances along the axes, largest first
    axes: np.ndarray     # one axis in each row


def spectrum(X: np.ndarray) -> Spectrum:
    X = X.astype(np.float64)
    mean = X.mean(axis=0)
    values, vectors = np.linalg.eigh((X - mean).T @ (X - mean) / len(X))
    return Spectrum(mean, np.maximum(values[::-1], 0), vectors[:, ::-1].T)


def log_likelihood(s: Spectrum, k: int, X: np.ndarray) -> np.ndarray:
    """log N(x; mean, W W' + s2 I) for each row, at the best W and s2: s2 is the mean of the variances left out."""
    d = len(s.mean)
    s2 = s.values[k:].mean()
    centred = X.astype(np.float64) - s.mean
    along = (centred @ s.axes[:k].T) ** 2
    rest = np.sum(centred**2, axis=1) - along.sum(axis=1)
    log_det = np.sum(np.log(s.values[:k])) + (d - k) * np.log(s2)
    return -0.5 * (d * np.log(2 * np.pi) + log_det + (along / s.values[:k]).sum(axis=1) + rest / s2)


def codes(s: Spectrum, k: int, X: np.ndarray) -> np.ndarray:
    return (X.astype(np.float64) - s.mean) @ s.axes[:k].T


def rebuild(s: Spectrum, k: int, X: np.ndarray) -> np.ndarray:
    return s.mean + codes(s, k, X) @ s.axes[:k]
