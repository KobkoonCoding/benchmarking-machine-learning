import numpy as np
import pytest
import torch

from fiveideas.net import Net, one_hot
from fiveideas.optim import Adam, Momentum


def problem(seed=0, n=40, sizes=(6, 9, 7, 4)):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, sizes[0])), one_hot(rng.integers(0, sizes[-1], n), sizes[-1])


def twin(net, theta, activation):
    """The same network in PyTorch, with the same weights."""
    act = {"tanh": torch.nn.Tanh, "relu": torch.nn.ReLU}[activation]
    mods = []
    for k, (W, b) in enumerate(net.unpack(theta)):
        layer = torch.nn.Linear(*W.shape, dtype=torch.float64)
        layer.weight.data, layer.bias.data = torch.tensor(W.T.copy()), torch.tensor(b.copy())
        mods += [layer] + ([act()] if k < len(net.slices) - 1 else [])
    return torch.nn.Sequential(*mods)


def flat(model, what=lambda p: p):
    return np.concatenate([part for m in model if isinstance(m, torch.nn.Linear)
                           for part in (what(m.weight).detach().numpy().T.ravel(), what(m.bias).detach().numpy())])


@pytest.mark.parametrize("activation", ["tanh", "relu"])
def test_gradient_equals_pytorch(activation):
    X, T = problem()
    net = Net((6, 9, 7, 4), activation)
    theta = net.start(1)
    model = twin(net, theta, activation)
    loss = torch.nn.functional.cross_entropy(model(torch.tensor(X)), torch.tensor(T))
    loss.backward()
    ours, grad = net.loss_and_gradient(theta, X, T)
    assert abs(ours - loss.item()) < 1e-13
    assert abs(net.loss(theta, X, T) - ours) < 1e-14
    assert np.linalg.norm(grad - flat(model, lambda p: p.grad)) < 1e-12 * np.linalg.norm(grad)


@pytest.mark.parametrize("name", ["momentum", "adam"])
def test_training_equals_pytorch(name):
    """The step size matters: at 0.1 this problem is unstable, and a change of 1e-16 in the start grows to 1e-10 within our own code."""
    X, T = problem(n=64)
    net = Net((6, 9, 7, 4))
    theta = net.start(2)
    model = twin(net, theta, "tanh")
    ours, theirs = {"momentum": (Momentum(0.05), torch.optim.SGD(model.parameters(), 0.05, momentum=0.9)),
                    "adam": (Adam(0.01), torch.optim.Adam(model.parameters(), 0.01))}[name]
    state = ours.begin(theta)
    for k in range(500):
        rows = slice(16 * (k % 4), 16 * (k % 4) + 16)
        theta, state = ours.step(theta, state, net.loss_and_gradient(theta, X[rows], T[rows])[1])
        theirs.zero_grad()
        torch.nn.functional.cross_entropy(model(torch.tensor(X[rows])), torch.tensor(T[rows])).backward()
        theirs.step()
    assert np.max(np.abs(theta - flat(model))) < 1e-10


def test_hessian_equals_pytorch():
    X, T = problem(n=15, sizes=(3, 4, 3))
    net = Net((3, 4, 3))
    theta = net.start(3)

    def loss(vector):
        W1, b1, W2, b2 = vector[:12].reshape(3, 4), vector[12:16], vector[16:28].reshape(4, 3), vector[28:]
        return torch.nn.functional.cross_entropy(torch.tanh(torch.tensor(X) @ W1 + b1) @ W2 + b2, torch.tensor(T))

    reference = torch.autograd.functional.hessian(loss, torch.tensor(theta)).numpy()
    assert np.max(np.abs(net.hessian(theta, X, T) - reference)) < 1e-12
