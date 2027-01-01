import numpy as np
import torch
from scipy.stats import multivariate_normal
from sklearn.decomposition import PCA

from fiveideas import evidence, ppca, vae


def model_and_data(code=2, seed=0):
    rng = np.random.default_rng(seed)
    model = vae.Autoencoder(7, code, (6, 5), "tanh")
    theta = model.start(3, rng.random(7), 0.3, np.float64) + 0.05 * rng.standard_normal(model.size)
    return model, theta, rng.random((11, 7)), rng.standard_normal((11, code))


def torch_loss(model, theta, X, noise, weight):
    def run(net, part, h):
        start = 0
        for k, (_, _, (a, b)) in enumerate(net.slices):
            h = h @ part[start:start + a * b].reshape(a, b) + part[start + a * b:start + a * b + b]
            start += a * b + b
            h = torch.tanh(h) if k < len(net.slices) - 1 else h
        return h
    enc, dec, g = theta[:model.cut[0]], theta[model.cut[0]:model.cut[1]], theta[-1]
    X = torch.tensor(X)
    m, l = run(model.encoder, enc, X).split(model.code, dim=1)
    q = torch.distributions.Normal(m, torch.exp(l / 2))
    mean = run(model.decoder, dec, m + torch.exp(l / 2) * torch.tensor(noise))
    logp = torch.distributions.Normal(mean, torch.exp(g / 2)).log_prob(X).sum()
    kl = torch.distributions.kl_divergence(q, torch.distributions.Normal(0.0, 1.0)).sum()
    return (-logp + weight * kl) / len(X)


def test_loss_and_gradient_equal_pytorch():
    for weight in (1.0, 0.3):
        model, theta, X, noise = model_and_data()
        t = torch.tensor(theta, requires_grad=True)
        reference = torch_loss(model, t, X, noise, weight)
        reference.backward()
        loss, grad = model.loss_and_gradient(theta, X, noise, weight)
        assert abs(loss - reference.item()) < 1e-10 * abs(loss)
        assert np.linalg.norm(grad - t.grad.numpy()) < 1e-10 * np.linalg.norm(grad)


def test_bound_is_minus_the_loss():
    model, theta, X, _ = model_and_data()
    rng = np.random.default_rng(5)
    losses = [model.loss_and_gradient(theta, X, rng.standard_normal((11, 2)))[0] for _ in range(4000)]
    assert abs(model.bound(theta, X, rng, 4000).mean() + np.mean(losses)) < 4 * np.std(losses) / np.sqrt(2000)


def test_ppca_equals_scikit_learn_and_the_full_covariance():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((300, 6)) @ rng.standard_normal((6, 6)) + 2
    s = ppca.spectrum(X)
    for k in (1, 3):
        ours = ppca.log_likelihood(s, k, X)
        W2 = s.values[k:].mean()
        C = s.axes[:k].T @ np.diag(s.values[:k] - W2) @ s.axes[:k] + W2 * np.eye(6)
        assert np.allclose(ours, multivariate_normal(s.mean, C).logpdf(X), rtol=1e-10)
        assert abs(ours.mean() - PCA(k).fit(X * 1.0).score(X)) < 0.02
        assert np.allclose(ppca.rebuild(s, k, X), PCA(k).fit(X).inverse_transform(PCA(k).fit_transform(X)))


def straight_model(s: ppca.Spectrum, k: int):
    """The autoencoder that is exactly probabilistic PCA (Lucas and others 2019), written down without training."""
    d = len(s.mean)
    model = vae.Autoencoder(d, k, ())
    s2 = s.values[k:].mean()
    W = s.axes[:k] * np.sqrt(s.values[:k] - s2)[:, None]
    M = np.diag(s.values[:k])
    V = W.T @ np.linalg.inv(M)
    enc = np.concatenate([np.hstack([V, np.zeros((d, k))]).ravel(), -s.mean @ V, np.log(s2 / s.values[:k])])
    return model, np.concatenate([enc, W.ravel(), s.mean, [np.log(s2)]])


def test_straight_autoencoder_is_ppca_in_all_three_likelihoods():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((200, 5)) @ rng.standard_normal((5, 5)) * 0.5 + 1
    s = ppca.spectrum(X)
    model, theta = straight_model(s, 2)
    exact = ppca.log_likelihood(s, 2, X)
    assert np.allclose(evidence.importance_bound(model, theta, X, rng, 3), exact)  # q is the true posterior: no error at all
    assert np.allclose(evidence.plane_integral(model, theta, X, 0.05, 7), exact, atol=1e-6)
    assert abs(model.bound(theta, X, rng, 3000).mean() - exact.mean()) < 0.02
    grad = model.loss_and_gradient(np.tile(theta, 1), np.tile(X, (400, 1)), rng.standard_normal((80000, 2)))[1]
    assert np.max(np.abs(grad)) < 0.05  # and it is a resting point of our training loss


def test_bounds_are_ordered():
    model, theta, X, _ = model_and_data()
    rng = np.random.default_rng(6)
    low, middle, exact = model.bound(theta, X, rng, 2000).mean(), evidence.importance_bound(model, theta, X, rng, 2000).mean(), evidence.plane_integral(model, theta, X, 0.05, 6).mean()
    assert low < middle <= exact + 0.01
    assert exact - middle < 0.05


def test_dequantised_levels_stay_in_their_cell():
    levels = np.array([[0, 128, 255]], np.uint8)
    x = vae.dequantise(np.repeat(levels, 500, 0), np.random.default_rng(0))
    assert np.all((x * 256).astype(int) == levels) and x.dtype == np.float32
    assert np.all(x.std(axis=0) > 0.0005)


def test_training_improves_and_returns_the_best_weights():
    rng = np.random.default_rng(3)
    levels = np.clip(128 + 90 * np.sin(rng.random((400, 1)) * 6 + np.arange(12)), 0, 255).astype(np.uint8)
    model = vae.Autoencoder(12, 2, (16,), "tanh")
    theta, course = vae.train(model, levels[:300], levels[300:], 0, 30, 2e-2, 50)
    held = vae.dequantise(levels[300:], np.random.default_rng(99))
    assert course[-1][1] > course[0][1] + 3
    assert np.isclose(model.bound(theta, held, np.random.default_rng(98)).mean(), max(c[1] for c in course), rtol=1e-4)


def test_peak_integral_is_exact_for_the_straight_model_even_with_a_very_sharp_peak():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((200, 5)) @ (rng.standard_normal((5, 5)) * [[3], [2], [0.003], [0.003], [0.003]]) + 1
    s = ppca.spectrum(X)
    model, theta = straight_model(s, 2)
    exact = ppca.log_likelihood(s, 2, X[:40])
    assert np.sqrt(s.values[2:].mean() / s.values[1]) < 0.01                        # the code is known to better than a hundredth
    assert np.allclose(evidence.peak_integral(model, theta, X[:40]), exact, atol=1e-3)
    assert np.max(np.abs(evidence.plane_integral(model, theta, X[:40]) - exact)) > 1  # a plain grid fails here


def test_peak_integral_equals_the_fine_grid_on_a_curved_model():
    model, theta, X, _ = model_and_data(seed=4)
    theta = theta.copy()
    theta[-1] = np.log(0.01)
    assert np.allclose(evidence.peak_integral(model, theta, X, width=6, side=41), evidence.plane_integral(model, theta, X, 0.01, 5), atol=0.05)


def test_training_returns_the_best_and_not_the_last_weights():
    """Nine training pictures, so that the bound on new pictures falls again after a while."""
    rng = np.random.default_rng(8)
    levels = np.clip(128 + 60 * rng.standard_normal((9, 1)) * np.sin(np.arange(12)) + 25 * rng.standard_normal((9, 12)), 0, 255).astype(np.uint8)
    held = np.clip(128 + 60 * rng.standard_normal((60, 1)) * np.sin(np.arange(12)) + 25 * rng.standard_normal((60, 12)), 0, 255).astype(np.uint8)
    model = vae.Autoencoder(12, 2, (32,), "tanh")
    theta, course = vae.train(model, levels, held, 0, 300, 2e-2, 9)
    values = [c[1] for c in course]
    now = model.bound(theta, vae.dequantise(held, np.random.default_rng(99)), np.random.default_rng(98)).mean()
    assert max(values) > values[-1] + 1 and np.isclose(now, max(values), rtol=1e-4)
