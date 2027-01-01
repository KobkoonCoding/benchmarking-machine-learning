"""A variational autoencoder (Kingma and Welling 2014), Gaussian pixels with one shared, learned variance s2.

    encoder  x -> m(x), l(x) = log variance;     code  z = m + exp(l/2) e,  e ~ N(0, I);     decoder  z -> f(z)
    loss of one picture = d/2 log(2 pi s2) + |x - f(z)|^2 / (2 s2)  +  w * 1/2 sum(m^2 + exp(l) - 1 - l)

With w = 1 this is minus the lower bound of log p(x). All weights and g = log s2 are one flat vector.
"""
from __future__ import annotations

import numpy as np

from .net import Net
from .optim import Adam, batches


class Autoencoder:
    def __init__(self, pixels: int, code: int, hidden: tuple[int, ...] = (512, 256), activation: str = "relu"):
        self.pixels, self.code = pixels, code
        self.encoder = Net((pixels, *hidden, 2 * code), activation)
        self.decoder = Net((code, *reversed(hidden), pixels), activation)
        self.cut = self.encoder.size, self.encoder.size + self.decoder.size
        self.size = self.cut[1] + 1

    def start(self, seed: int, mean: np.ndarray, variance: float, dtype=np.float32) -> np.ndarray:
        """Random weights, small in both last layers; the decoder begins at the mean picture and the noise at the total variance."""
        enc, dec = self.encoder.start(2 * seed), self.decoder.start(2 * seed + 1)
        enc[self.encoder.slices[-1][0]] *= 0.1
        dec[self.decoder.slices[-1][0]] *= 0.1
        dec[self.decoder.slices[-1][1]] = mean
        return np.concatenate([enc, dec, [np.log(variance)]]).astype(dtype)

    def split(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        return theta[:self.cut[0]], theta[self.cut[0]:self.cut[1]], theta[-1]

    def encode(self, theta: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean and log variance of the code."""
        out = self.encoder.activations(theta[:self.cut[0]], X)[-1]
        return out[:, :self.code], out[:, self.code:]

    def decode(self, theta: np.ndarray, z: np.ndarray) -> np.ndarray:
        return self.decoder.activations(theta[self.cut[0]:self.cut[1]], z)[-1]

    def loss_and_gradient(self, theta: np.ndarray, X: np.ndarray, noise: np.ndarray, weight: float = 1.0) -> tuple[float, np.ndarray]:
        n = len(X)
        enc, dec, g = self.split(theta)
        down = self.encoder.activations(enc, X)
        m, l = down[-1][:, :self.code], down[-1][:, self.code:]
        spread = np.exp(0.5 * l)
        up = self.decoder.activations(dec, m + spread * noise)
        miss, s2 = up[-1] - X, np.exp(g)
        square = float(np.sum(miss * miss))
        divergence = 0.5 * float(np.sum(m * m + spread * spread - 1 - l))
        loss = 0.5 * self.pixels * (np.log(2 * np.pi) + float(g)) + square / (2 * float(s2) * n) + weight * divergence / n

        grad = np.empty_like(theta)
        grad[self.cut[0]:self.cut[1]], to_code = self.decoder.backward(dec, up, miss / (s2 * n))
        to_m = to_code + weight * m / n
        to_l = 0.5 * to_code * spread * noise + 0.5 * weight * (spread * spread - 1) / n
        grad[:self.cut[0]] = self.encoder.backward(enc, down, np.hstack([to_m, to_l]), to_input=False)[0]
        grad[-1] = 0.5 * self.pixels - square / (2 * float(s2) * n)
        return loss, grad

    def bound(self, theta: np.ndarray, X: np.ndarray, rng: np.random.Generator, repeats: int = 1) -> np.ndarray:
        """Lower bound of log p(x) for each picture; the divergence is exact, the picture term is an average over `repeats` codes."""
        m, l = self.encode(theta, X)
        g = float(theta[-1])
        square = np.zeros(len(X))
        for _ in range(repeats):
            z = m + np.exp(0.5 * l) * rng.standard_normal(m.shape).astype(m.dtype)
            square += np.sum((self.decode(theta, z) - X).astype(np.float64) ** 2, axis=1) / repeats
        divergence = 0.5 * np.sum((m**2 + np.exp(l) - 1 - l).astype(np.float64), axis=1)
        return -0.5 * self.pixels * (np.log(2 * np.pi) + g) - square / (2 * np.exp(g)) - divergence


def dequantise(levels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Grey levels 0 to 255 to (level + u)/256 with uniform u, so that a density makes sense (Theis and others 2016)."""
    return ((levels + rng.random(levels.shape, dtype=np.float32)) / 256).astype(np.float32)


def train(model: Autoencoder, levels: np.ndarray, held: np.ndarray, seed: int, epochs: int, rate: float, batch: int = 200,
          warm: int = 5, decay: float = 0.0, start: np.ndarray | None = None) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Adam with a cosine step size. Keeps the weights with the best bound on the pictures `held`. Returns them and the course of both bounds."""
    rng = np.random.default_rng([seed, 7])
    fixed = dequantise(held, np.random.default_rng(99))
    theta = model.start(seed, levels.mean(axis=0) / 256, float(np.var(levels / 256.0, axis=0).mean())) if start is None else start
    rule = Adam(rate)
    state, best, best_value, course = rule.begin(theta), theta, -np.inf, []
    steps, step = epochs * -(-len(levels) // batch), 0
    for epoch in range(epochs):
        weight, total = min(1.0, (epoch + 1) / max(warm, 1)), 0.0
        for rows in batches(len(levels), batch, rng):
            X = dequantise(levels[rows], rng)
            loss, grad = model.loss_and_gradient(theta, X, rng.standard_normal((len(rows), model.code), dtype=np.float32), weight)
            size = rate * (0.5 + 0.5 * np.cos(np.pi * step / steps))
            theta, state = rule.step(theta * np.float32(1 - size * decay) if decay else theta, state, grad, np.float32(size))
            total, step = total + loss * len(rows), step + 1
        value = float(model.bound(theta, fixed, np.random.default_rng(98)).mean())
        course.append((-total / len(levels), value))
        if value > best_value:
            best, best_value = theta, value
    return best, course
