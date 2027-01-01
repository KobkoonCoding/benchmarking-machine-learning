"""A fully connected network: loss, gradient (backpropagation) and exact Hessian-vector product.

All weights live in one flat vector `theta`, so that optimisers, paths and curvature are plain linear algebra.
Layer l:  z_l = a_{l-1} W_l + b_l,  a_l = phi(z_l),  a_0 = X; the last layer is linear and goes into a softmax.
"""
from __future__ import annotations

import numpy as np

# name: (phi, phi' as a function of the activation a, phi'' as a function of a)
ACTIVATIONS = {
    "tanh": (np.tanh, lambda a: 1 - a * a, lambda a: -2 * a * (1 - a * a)),
    "relu": (lambda z: np.maximum(z, 0), lambda a: (a > 0).astype(a.dtype), np.zeros_like),
}


def log_softmax(z: np.ndarray) -> np.ndarray:
    shifted = z - z.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def one_hot(y: np.ndarray, classes: int) -> np.ndarray:
    return np.eye(classes)[y]


class Net:
    def __init__(self, sizes: tuple[int, ...], activation: str = "tanh"):
        self.sizes = tuple(sizes)
        self.phi, self.slope, self.bend = ACTIVATIONS[activation]
        self.gain = 2.0 if activation == "relu" else 1.0
        self.slices, start = [], 0
        for a, b in zip(self.sizes, self.sizes[1:]):
            self.slices.append((slice(start, start + a * b), slice(start + a * b, start + a * b + b), (a, b)))
            start += a * b + b
        self.size = start

    def unpack(self, theta: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(theta[w].reshape(shape), theta[b]) for w, b, shape in self.slices]

    def start(self, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        parts = []
        for _, _, (a, b) in self.slices:
            parts += [(rng.standard_normal((a, b)) * np.sqrt(self.gain / a)).ravel(), np.zeros(b)]
        return np.concatenate(parts)

    def activations(self, theta: np.ndarray, X: np.ndarray) -> list[np.ndarray]:
        a = [X]
        layers = self.unpack(theta)
        for k, (W, b) in enumerate(layers):
            z = a[-1] @ W + b
            a.append(z if k == len(layers) - 1 else self.phi(z))
        return a

    def probabilities(self, theta: np.ndarray, X: np.ndarray) -> np.ndarray:
        return np.exp(log_softmax(self.activations(theta, X)[-1]))

    def loss(self, theta: np.ndarray, X: np.ndarray, T: np.ndarray) -> float:
        """Mean cross-entropy against the target probabilities T."""
        return -float(np.sum(T * log_softmax(self.activations(theta, X)[-1]))) / len(X)

    def backward(self, theta: np.ndarray, a: list[np.ndarray], delta: np.ndarray, to_input: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
        """From dL/d(output) to dL/d(theta) and dL/d(input):
        delta_{l-1} = (delta_l W_l') phi'(z_{l-1}),  dL/dW_l = a_{l-1}' delta_l,  dL/db_l = sum delta_l."""
        grad = np.empty_like(theta)
        layers = self.unpack(theta)
        for k in range(len(layers) - 1, -1, -1):
            w, b, shape = self.slices[k]
            np.matmul(a[k].T, delta, out=grad[w].reshape(shape))
            grad[b] = delta.sum(axis=0)
            if k == 0 and not to_input:
                return grad, None
            delta = delta @ layers[k][0].T
            if k:
                delta = delta * self.slope(a[k])
        return grad, delta

    def loss_and_gradient(self, theta: np.ndarray, X: np.ndarray, T: np.ndarray) -> tuple[float, np.ndarray]:
        """Softmax and cross-entropy give dL/d(output) = (p - T)/n."""
        a = self.activations(theta, X)
        logp = log_softmax(a[-1])
        return -float(np.sum(T * logp)) / len(X), self.backward(theta, a, (np.exp(logp) - T) / len(X), to_input=False)[0]

    def hessian_vector(self, theta: np.ndarray, v: np.ndarray, X: np.ndarray, T: np.ndarray) -> np.ndarray:
        """H v exactly: the derivative of every line of the gradient in the direction v (a dot marks that derivative)."""
        layers, moves = self.unpack(theta), self.unpack(v)
        a, a_dot, z_dot = [X], [np.zeros_like(X)], [None]
        for k, ((W, b), (V, c)) in enumerate(zip(layers, moves)):
            z, dz = a[-1] @ W + b, a_dot[-1] @ W + a[-1] @ V + c
            last = k == len(layers) - 1
            a.append(z if last else self.phi(z))
            a_dot.append(dz if last else self.slope(a[-1]) * dz)
            z_dot.append(dz)
        p = np.exp(log_softmax(a[-1]))
        delta = (p - T) / len(X)
        delta_dot = p * (z_dot[-1] - np.sum(p * z_dot[-1], axis=1, keepdims=True)) / len(X)
        out = np.empty_like(theta)
        for k in range(len(layers) - 1, -1, -1):
            w, b, _ = self.slices[k]
            out[w] = (a_dot[k].T @ delta + a[k].T @ delta_dot).ravel()
            out[b] = delta_dot.sum(axis=0)
            if k:
                W, V = layers[k][0], moves[k][0]
                back = delta @ W.T
                delta_dot = (delta_dot @ W.T + delta @ V.T) * self.slope(a[k]) + back * self.bend(a[k]) * z_dot[k]
                delta = back * self.slope(a[k])
        return out

    def hessian(self, theta: np.ndarray, X: np.ndarray, T: np.ndarray) -> np.ndarray:
        H = np.stack([self.hessian_vector(theta, e, X, T) for e in np.eye(self.size)])
        return (H + H.T) / 2
