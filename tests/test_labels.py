import graphlearning as gl
import numpy as np
import pytest
from sklearn.datasets import load_digits
from sklearn.neighbors import NearestNeighbors
from sklearn.semi_supervised import LabelSpreading

from fiveideas import labels as L


@pytest.fixture(scope="module")
def digits():
    X, y = load_digits(return_X_y=True)
    X, y = X[:600] / 16, y[:600]
    D = L.squared_distances(X)
    index, square = L.nearest(D, 10)
    draws = [L.draw_labels(y, n, np.random.default_rng(n)) for n in (10, 30, 60)]
    return X, y, D, index, square, L.graph(index, square), draws


def test_neighbours_equal_scikit_learn(digits):
    X, _, _, _, square, _, _ = digits
    reference = NearestNeighbors(n_neighbors=11).fit(X).kneighbors(X)[0][:, 1:] ** 2
    assert np.allclose(square, reference, atol=1e-4)


def test_graph_methods_equal_the_published_library(digits):
    X, y, _, index, square, W, draws = digits
    me = np.arange(len(X))[:, None]
    theirs = gl.weightmatrix.knn(None, 10, knn_data=(np.hstack([me, index]), np.sqrt(np.hstack([0 * me, square]))))
    assert abs(W - theirs).max() < 1e-12
    for ours, model in ((L.poisson_learning(W, draws, y, 10), gl.ssl.poisson(W, tol=1e-6)), (L.laplace_learning(W, draws, y, 10), gl.ssl.laplace(W, tol=1e-8))):
        for d, rows in enumerate(draws):
            reference = model.fit(rows, y[rows]).argmax(axis=1)
            assert np.mean(ours[d] == reference) > 0.995


def test_label_spreading_equals_scikit_learn(digits):
    _, y, _, _, _, W, draws = digits
    ours = L.label_spreading(W, draws, y, 10, 0.9)
    for d, rows in enumerate(draws):
        partly = np.full(len(y), -1)
        partly[rows] = y[rows]
        model = LabelSpreading(kernel=lambda a, b: W.toarray(), alpha=0.9, max_iter=2000, tol=1e-9)
        reference = model.fit(np.zeros((len(y), 1)), partly).label_distributions_.argmax(axis=1)
        assert np.mean(ours[d] == reference) == 1


def test_solver_solves_every_column():
    rng = np.random.default_rng(0)
    M = rng.standard_normal((30, 30))
    A, B = M @ M.T + np.eye(30), rng.standard_normal((30, 4)) * [1, 1e-6, 1e6, 0]
    F = L.solve(A, B, 1e-10)
    assert np.allclose(F[:, :3], np.linalg.solve(A, B)[:, :3], rtol=1e-6) and np.all(F[:, 3] == 0)


def test_draws_hold_every_class_and_no_picture_twice():
    y = np.repeat(np.arange(5), [1, 2, 50, 50, 50])
    rows = L.draw_labels(y, 12, np.random.default_rng(1))
    assert len(set(rows)) == 12 and set(y[rows]) == set(range(5))


def test_score_ignores_the_labelled_pictures():
    y = np.array([0, 1, 1, 0])
    assert L.score(np.array([0, 0, 1, 1]), y, np.array([1])) == pytest.approx(2 / 3)


def test_rewiring_lowers_agreement_as_expected(digits):
    _, y, _, index, *_ = digits
    before = L.agreement(index, y)
    assert L.agreement(L.rewire(index, 0.0, np.random.default_rng(0)), y) == before > 0.9
    after = L.agreement(L.rewire(index, 0.5, np.random.default_rng(0)), y)
    assert abs(after - (0.5 * before + 0.5 * 0.1)) < 0.03


def test_classifiers_learn_and_see_only_the_labels(digits):
    X, y, D, _, _, _, draws = digits
    rows = draws[2]
    hidden = np.where(np.isin(np.arange(len(y)), rows), y, (y + 1) % 10)  # wrong labels everywhere else must change nothing
    for method in (lambda t: L.logistic(X, D, rows, t, 10.0), lambda t: L.kernel_machine(X, D, rows, t, 10.0, 1.0), lambda t: L.nearest_label(X, D, rows, t),
                   lambda t: L.self_training(X, rows, t, 10.0, 0.9)):
        guess = method(y)
        assert L.score(guess, y, rows) > 0.75
        assert np.array_equal(guess, method(hidden))


def test_poisson_learning_on_a_graph_in_pieces():
    """Two separate pieces: each must be answered as if the other did not exist, and nothing may overflow."""
    rng = np.random.default_rng(0)
    X = np.vstack([rng.standard_normal((60, 2)), rng.standard_normal((60, 2)) + [4, 0], rng.standard_normal((40, 2)) + [100, 0]])
    y = np.repeat([0, 1, 2], [60, 60, 40])
    index, square = L.nearest(L.squared_distances(X), 6)
    W = L.graph(index, square)
    rows = np.array([3, 5, 70, 90, 130])
    with np.errstate(over="raise", invalid="raise"):
        guess = L.poisson_learning(W, [rows], y, 3)[0]
    alone = L.poisson_learning(W[:120][:, :120], [rows[:4]], y[:120], 3)[0]
    assert np.array_equal(guess[:120], alone) and np.all(guess[120:] == 2) and np.mean(guess == y) > 0.9


def test_a_draw_never_repeats_a_picture_even_when_almost_all_are_drawn():
    y = np.repeat(np.arange(4), 5)
    for seed in range(50):
        assert sorted(L.draw_labels(y, 20, np.random.default_rng(seed))) == list(range(20))


def test_self_training_adds_only_sure_guesses(digits):
    """With a bar above 1 nothing is ever added, and the result is plain logistic regression."""
    X, y, D, _, _, _, draws = digits
    rows = draws[1]
    alone = L.self_training(X, rows, y, 10.0, 1.1)
    assert np.mean(alone == L.logistic(X, D, rows, y, 10.0)) > 0.98
    assert np.mean(L.self_training(X, rows, y, 10.0, 0.5) != alone) > 0.01


def test_fill_in_names_your_own_items():
    rng = np.random.default_rng(5)
    truth = rng.permutation(np.repeat([3, 7], 60))
    X = rng.standard_normal((120, 2)) + np.where(truth == 3, 0, 6)[:, None]
    known = np.full(120, -1)
    for kind in (3, 7):
        known[np.flatnonzero(truth == kind)[:2]] = kind
    assert np.array_equal(L.fill_in(X, known), truth)
    for wrong in (np.full(120, -1), known[:50]):
        with pytest.raises(ValueError):
            L.fill_in(X, wrong)
