"""Two optimisers. A step maps (weights, state, gradient) to new weights and new state; nothing is changed in place."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

PIECE = 16384


class Momentum(NamedTuple):
    """v <- mu v + g,  theta <- theta - rate v."""
    rate: float
    mu: float = 0.9

    def begin(self, theta):
        return np.zeros_like(theta)

    def step(self, theta, v, grad):
        v = self.mu * v + grad
        return theta - self.rate * v, v


class Adam(NamedTuple):
    """Kingma and Ba 2015, with the two bias corrections."""
    rate: float
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8

    def begin(self, theta):
        return np.zeros_like(theta), np.zeros_like(theta), 0

    def step(self, theta, state, grad, rate=None):
        """Works through the weights in pieces that fit into the processor's cache."""
        m, s, k = state
        k += 1
        size = (self.rate if rate is None else rate) / (1 - self.beta1**k)
        new_theta, new_m, new_s = np.empty_like(theta), np.empty_like(m), np.empty_like(s)
        for i in range(0, len(theta), PIECE):
            p = slice(i, i + PIECE)
            new_m[p] = self.beta1 * m[p] + (1 - self.beta1) * grad[p]
            new_s[p] = self.beta2 * s[p] + (1 - self.beta2) * grad[p] * grad[p]
            new_theta[p] = theta[p] - size * new_m[p] / (np.sqrt(new_s[p] / (1 - self.beta2**k)) + self.eps)
        return new_theta, (new_m, new_s, k)


def batches(n: int, size: int, rng: np.random.Generator):
    """The numbers 0 to n-1 in random order, cut into batches."""
    order = rng.permutation(n)
    for i in range(0, n, size):
        yield order[i:i + size]
