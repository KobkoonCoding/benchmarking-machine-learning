"""Learning from few labels: graph methods that use the unlabelled pictures, and classifiers that see only the labels.

All solvers treat many label draws at once. Graph weights, Laplace learning and Poisson learning follow Calder and others 2020 and their library
GraphLearning (MIT licence).
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC


# ---- distances and graphs

def squared_distances(X: np.ndarray) -> np.ndarray:
    X = X.astype(np.float32)
    size = np.sum(X * X, axis=1)
    D = -2 * (X @ X.T)
    D += size[:, None]
    D += size
    np.fill_diagonal(D, 0)
    return np.maximum(D, 0, out=D)


def nearest(D: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Indices and squared distances of the k nearest others, nearest first."""
    index = np.empty((len(D), k), dtype=np.int64)
    for i in range(len(D)):
        row = D[i].copy()
        row[i] = np.inf
        part = np.argpartition(row, k)[:k]
        index[i] = part[np.argsort(row[part], kind="stable")]
    return index, np.take_along_axis(D, index, axis=1).astype(np.float64)


def graph(index: np.ndarray, square: np.ndarray) -> sparse.csr_matrix:
    """Weights exp(-4 |x_i - x_j|^2 / d_k(x_i)^2) for the k nearest neighbours, then (W + W')/2 (Calder and others 2020)."""
    n, k = index.shape
    weight = np.exp(-4 * square / np.maximum(square[:, -1:], 1e-12))
    W = sparse.csr_matrix((weight.ravel(), (np.repeat(np.arange(n), k), index.ravel())), (n, n))
    return ((W + W.T) / 2).tocsr()


def rewire(index: np.ndarray, share: float, rng: np.random.Generator) -> np.ndarray:
    """Each link is replaced with probability `share` by a link to a random picture."""
    n, k = index.shape
    others = (np.arange(n)[:, None] + rng.integers(1, n, (n, k))) % n
    return np.where(rng.random((n, k)) < share, others, index)


def agreement(index: np.ndarray, y: np.ndarray) -> float:
    """Share of links that join two pictures of the same class."""
    return float(np.mean(y[index] == y[:, None]))


# ---- solvers that take many right-hand sides at once

def solve(A, B: np.ndarray, tolerance: float = 1e-6, cap: int = 3000) -> np.ndarray:
    """Conjugate gradients for a symmetric positive (semi)definite A, every column of B on its own."""
    F, r = np.zeros_like(B), B.copy()
    p, rr = r.copy(), np.sum(r * r, axis=0)
    target = tolerance**2 * np.maximum(rr, 1e-300)
    for _ in range(cap):
        if np.all(rr <= target):
            break
        Ap = A @ p
        step = np.where(rr > target, rr / np.maximum(np.sum(p * Ap, axis=0), 1e-300), 0.0)
        F += step * p
        r -= step * Ap
        new = np.sum(r * r, axis=0)
        p = r + new / np.maximum(rr, 1e-300) * p
        rr = new
    return F


def _sources(n: int, draws: list[np.ndarray], y: np.ndarray, classes: int) -> np.ndarray:
    """One column for each draw and class: 1 at the labelled pictures of that class."""
    Y = np.zeros((n, len(draws) * classes))
    for d, rows in enumerate(draws):
        Y[rows, d * classes + y[rows]] = 1
    return Y


def _winners(F: np.ndarray, classes: int) -> np.ndarray:
    return F.reshape(len(F), -1, classes).argmax(axis=2).T


def label_spreading(W, draws, y, classes: int, alpha: float) -> np.ndarray:
    """(I - a S) F = (1 - a) Y with S = D^-1/2 W D^-1/2 (Zhou and others 2004). One row of guesses for each draw."""
    scale = sparse.diags(1 / np.sqrt(np.asarray(W.sum(axis=1)).ravel()))
    A = sparse.identity(W.shape[0], format="csr") - alpha * (scale @ W @ scale)
    return _winners(solve(A.tocsr(), (1 - alpha) * _sources(W.shape[0], draws, y, classes)), classes)


def fill_in(X: np.ndarray, known: np.ndarray, neighbours: int = 5, alpha: float = 0.95) -> np.ndarray:
    """Label spreading for your own data. X: one row of numbers for each item. known: its label, a whole number from 0 up, or -1 if unknown.
    Returns a label for every item; the known ones stay as they are."""
    X, known = np.asarray(X, dtype=float), np.asarray(known)
    rows = np.flatnonzero(known >= 0)
    if X.ndim != 2 or known.shape != (len(X),):
        raise ValueError("X needs one row for each item, and known one label for each row")
    if not np.isfinite(X).all():
        raise ValueError("X holds missing or infinite values")
    if len(np.unique(known[rows])) < 2:
        raise ValueError("at least two different labels must be known")
    if not 0 < neighbours < len(X) or not 0 < alpha < 1:
        raise ValueError("neighbours must lie between 1 and the number of items minus 1, alpha between 0 and 1")
    kinds, place = np.unique(known[rows], return_inverse=True)
    y = np.zeros(len(X), dtype=int)
    y[rows] = place
    guess = kinds[label_spreading(graph(*nearest(squared_distances(X), neighbours)), [rows], y, len(kinds), alpha)[0]]
    guess[rows] = known[rows]
    return guess


def poisson_learning(W, draws, y, classes: int) -> np.ndarray:
    """L u = sum over labelled j of (y_j - mean y) at j (Calder and others 2020), solved in the symmetric form D^-1/2 L D^-1/2.

    A graph may fall into pieces. The equation then has a solution only if the sources of each piece sum to zero, so the mean is taken piece by piece
    (for a connected graph this is the published method). A piece whose labels are all of one class gets that class."""
    n = W.shape[0]
    pieces, piece = connected_components(W, directed=False)
    B = _sources(n, draws, y, classes)
    for d, rows in enumerate(draws):
        columns = slice(d * classes, (d + 1) * classes)
        for q in np.unique(piece[rows]):
            here = rows[piece[rows] == q]
            B[here, columns] -= B[here, columns].mean(axis=0)
    root = 1 / np.sqrt(np.asarray(W.sum(axis=1)).ravel())
    A = (sparse.identity(n, format="csr") - sparse.diags(root) @ W @ sparse.diags(root)).tocsr()
    out = _winners(root[:, None] * solve(A, root[:, None] * B, 1e-5, 1000), classes)
    if pieces > 1:
        for d, rows in enumerate(draws):
            for q in np.unique(piece[rows]):
                found = np.unique(y[rows[piece[rows] == q]])
                if len(found) == 1:
                    out[d, piece == q] = found[0]
    return out


def laplace_learning(W, draws, y, classes: int) -> np.ndarray:
    """Harmonic functions (Zhu and others 2003), also called label propagation: labels stay fixed, every other value is the weighted mean of its neighbours."""
    degree = np.asarray(W.sum(axis=1)).ravel()
    L = (sparse.diags(degree) - W).tocsr()
    out = np.empty((len(draws), W.shape[0]), dtype=np.int64)
    for d, rows in enumerate(draws):
        free = np.setdiff1d(np.arange(W.shape[0]), rows)
        root = sparse.diags(1 / np.sqrt(degree[free]))
        Y = np.eye(classes)[y[rows]]
        v = root @ solve((root @ L[free][:, free] @ root).tocsr(), root @ (-(L[free][:, rows] @ Y)), 1e-5, 1000)
        out[d, free], out[d, rows] = v.argmax(axis=1), y[rows]
    return out


# ---- classifiers

def _scaled(X: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Centred at the labelled pictures and divided by their mean length, so one penalty fits every dataset."""
    centred = X - X[rows].mean(axis=0)
    return centred / np.sqrt(np.mean(np.sum(centred[rows] ** 2, axis=1)))


def logistic(X, D, rows, y, C: float) -> np.ndarray:
    Z = _scaled(X, rows)
    return LogisticRegression(alpha=1 / C, max_iter=500).fit(Z[rows], y[rows]).predict(Z)


def kernel_machine(X, D, rows, y, C: float, g: float) -> np.ndarray:
    """Support vector machine with the kernel exp(-g |x - x'|^2 / median squared distance between labelled pictures)."""
    near = D[:, rows].astype(np.float64)
    K = np.exp(-g * near / np.median(near[rows][~np.eye(len(rows), dtype=bool)]))
    return SVC(C=C, kernel="precomputed").fit(K[rows], y[rows]).predict(K)


def nearest_label(X, D, rows, y) -> np.ndarray:
    return y[rows][np.argmin(D[:, rows], axis=1)]


def self_training(P, rows, y, C: float, sure: float, rounds: int = 10) -> np.ndarray:
    """Logistic regression that adds its own sure guesses to its labels and learns again. P: principal components of all pictures."""
    Z = _scaled(P, rows)
    known, label = np.zeros(len(P), dtype=bool), np.empty(len(P), dtype=np.int64)
    known[rows], label[rows] = True, y[rows]
    for _ in range(rounds):
        model = LogisticRegression(alpha=1 / C, max_iter=200, tol=1e-3).fit(Z[known], label[known])
        p = model.predict_proba(Z)
        guess = model.classes_[p.argmax(axis=1)]
        new = np.zeros_like(known)
        new[rows] = True
        new |= p.max(axis=1) >= sure
        label = np.where(np.isin(np.arange(len(P)), rows), label, guess)
        if np.array_equal(new, known):
            break
        known = new
    return guess


# ---- draws and scores

def draw_labels(y: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """n pictures to label: one of each class, the rest at random."""
    first = np.array([rng.choice(np.flatnonzero(y == c)) for c in np.unique(y)])
    rest = rng.permutation(np.setdiff1d(np.arange(len(y)), first))
    return np.concatenate([first, rest[:n - len(first)]])


def score(guess: np.ndarray, y: np.ndarray, rows: np.ndarray) -> float:
    """Accuracy on the pictures without a label."""
    free = np.ones(len(y), dtype=bool)
    free[rows] = False
    return float(np.mean(guess[free] == y[free]))
