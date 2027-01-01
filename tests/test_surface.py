import numpy as np

from fiveideas import surface
from fiveideas.net import Net, one_hot


def setup():
    rng = np.random.default_rng(0)
    net = Net((5, 6, 3))
    X, T = rng.standard_normal((30, 5)), one_hot(rng.integers(0, 3, 30), 3)
    return net, net.start(1), X, T


def test_plane_of_a_flat_path_holds_everything():
    rng = np.random.default_rng(1)
    basis = np.linalg.qr(rng.standard_normal((50, 2)))[0].T
    path = rng.standard_normal((20, 2)) @ basis * [1.0] + 3.0
    plane, seen, share = surface.path_plane(path)
    assert abs(share[:2].sum() - 1) < 1e-12
    assert np.allclose(path[-1] + seen @ plane, path)
    assert np.allclose(seen[-1], 0)


def test_random_walk_matches_theory():
    steps = np.random.default_rng(2).standard_normal((400, 6000))
    share = surface.path_plane(np.cumsum(steps, axis=0))[2]
    assert np.allclose(share[:3], surface.random_walk_shares(3), rtol=0.05)
    assert abs(surface.random_walk_shares(200000).sum() - 1) < 1e-5


def test_filter_direction_has_the_length_of_each_neuron_and_no_bias():
    net, theta, _, _ = setup()
    d = surface.filter_direction(net, theta, np.random.default_rng(3))
    groups = surface.neurons(net)
    assert len(groups) == 9 and [len(g) for g in groups] == [5] * 6 + [6] * 3
    for g in groups:
        assert np.isclose(np.linalg.norm(d[g]), np.linalg.norm(theta[g]))
    assert np.all(d[np.setdiff1d(np.arange(net.size), np.concatenate(groups))] == 0)


def test_expected_curvature_is_the_mean_over_directions():
    net, theta, X, T = setup()
    theta = theta * np.linspace(0.5, 3, net.size)
    H = net.hessian(theta, X, T)
    rng = np.random.default_rng(4)
    values = [d @ H @ d for d in (surface.filter_direction(net, theta, rng) for _ in range(20000))]
    assert abs(np.mean(values) - surface.expected_curvature(net, theta, H)) < 4 * np.std(values) / np.sqrt(len(values))


def test_seen_in_plane_finds_a_downhill_direction_between_the_axes():
    H = np.array([[1.0, 2.0], [2.0, 1.0]])
    assert np.isclose(surface.seen_in_plane(H, np.array([1.0, 0]), np.array([0, 1.0])), -1.0)


def test_heights_follow_the_axes():
    net, theta, X, T = setup()
    plane = np.eye(net.size)[:2]
    Z = surface.heights(net, theta, plane, np.array([0.0, 0.5]), np.array([0.0, 0.2, 0.3]), X, T)
    assert Z.shape == (3, 2)
    assert np.isclose(Z[2, 1], net.loss(theta + 0.5 * plane[0] + 0.3 * plane[1], X, T))
