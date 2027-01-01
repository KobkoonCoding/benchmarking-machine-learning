import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from fiveideas import physics_net as P
from fiveideas import spring as S


@pytest.mark.parametrize("kind", ["right", "square", "dry"])
def test_motion_equals_a_numerical_solver(kind):
    for seed in range(3):
        s = S.make(kind, seed)
        t = np.linspace(0, 8 * 2 * np.pi / s.omega, 300)
        friction = {"right": lambda v: 2 * s.strength * s.omega * v, "square": lambda v: s.strength * abs(v) * v,
                    "dry": lambda v: s.strength * s.omega**2 * np.tanh(v / 1e-3)}[kind]
        start = [np.cos(s.phase), -s.omega * np.sin(s.phase)]
        reference = solve_ivp(lambda _, y: [y[1], -friction(y[1]) - s.omega**2 * y[0]], (0, t[-1]), start, t_eval=t, rtol=1e-9, atol=1e-10, method="LSODA").y[0]
        assert np.max(np.abs(S.motion(s, t) - reference)) < (2e-3 if kind == "dry" else 1e-6)


def test_dry_friction_stops_for_good():
    s = S.Spring("dry", 6.0, 0.11, 1.0, 0.3)
    late = S.motion(s, np.linspace(6, 9, 50))
    assert np.ptp(late) == 0 and abs(late[0]) <= 0.11


def test_readings_have_the_stated_noise_and_extra_ones_change_nothing_before():
    s = S.make("right", 5)
    gaps = np.concatenate([S.readings(s, k)[1] - S.motion(s, S.readings(s, k)[0]) for k in range(200)])
    assert abs(gaps.std() / S.NOISE - 1) < 0.03
    t, y = S.readings(s, 1, 8)
    assert np.array_equal(y[:40], S.readings(s, 1)[1]) and np.all(t[40:] > 4 * 2 * np.pi / s.omega) and len(t) == 48


def test_least_squares_is_exact_without_noise_and_reaches_the_best_possible_spread():
    s = S.make("right", 7)
    t, _ = S.readings(s, 0)
    clean = S.motion(s, t)
    p = S.least_squares_fit(t, clean, (4, 9), 1.0)
    mu, k = S.constants(p)
    assert np.isclose(mu, 2 * s.strength * s.omega, rtol=1e-6) and np.isclose(k, s.omega**2, rtol=1e-8)
    with_offset = S.least_squares_fit(t, clean + 0.3, (4, 9), 1.0, offset=True)
    assert np.isclose(with_offset[4], 0.3, rtol=1e-6)
    found = np.array([S.constants(S.least_squares_fit(t, S.readings(s, seed)[1], (4, 9), 1.0)) for seed in range(150)])
    assert np.allclose(found.std(axis=0) / S.best_possible_spread(p, t, S.NOISE), 1, atol=0.2)


def test_derivatives_equal_autograd():
    plan = P.Plan(1.0, hidden=7, layers=3)
    theta = P.begin(plan, 0, 0)
    for x in (-0.7, 0.2):
        x = torch.tensor(x, requires_grad=True)
        u, du, ddu = P.with_derivatives(theta, x, plan)
        first = torch.autograd.grad(u, x, create_graph=True)[0]
        second = torch.autograd.grad(first, x)[0]
        assert abs(du - first) < 1e-12 and abs(ddu - second) < 1e-10


def test_network_with_the_equation_forecasts_and_finds_the_constants():
    s = S.make("right", 3)
    t = np.arange(40) * 4 * 2 * np.pi / s.omega / 40
    ahead = S.forecast_times(s)
    k0 = (2 * np.pi) ** 2
    good = P.fit(t, S.motion(s, t), 8 * 2 * np.pi / s.omega, P.Plan(10.0, first=8.0, hidden=48, layers=1), 0, 0.3, k0)
    assert S.relative_error(good.curve(ahead), S.motion(s, ahead)) < 0.05
    assert np.isclose(good.k, s.omega**2, rtol=0.01) and np.isclose(good.mu, 2 * s.strength * s.omega, rtol=0.05)


def test_error_measure():
    truth = np.array([1.0, -1.0])
    assert S.relative_error(0 * truth, truth) == 1 and np.isclose(S.relative_error(1.1 * truth, truth), 0.1)


def test_a_stuck_fit_gets_new_starts(monkeypatch):
    """The loss of least squares is a bar that a finished fit cannot stay above (docs/THEORY.md, fact 3)."""
    seen = []

    def fake(t, y, end, plan, seed, mu, k, offset=False):
        seen.append(seed)
        return P.Fit(None, mu, k, 0.0, 9.0 if seed < 20_000 else 0.5)

    monkeypatch.setattr(P, "fit", fake)
    y = np.array([-1.0, 1.0])
    best = P.fit_from([(1, 100), (1, 400)], np.array([0.0, 1.0]), y, 1.0, P.Plan(1.0), 7, 100.0, bar=1.0)
    assert best.loss == 0.5 and seen == [7, 7, 10_007, 10_007, 20_007, 20_007]


def test_wave_process_equals_scikit_learn_and_carries_a_wave_on():
    from sklearn.gaussian_process.kernels import RBF

    from fiveideas import rhythm
    rng = np.random.default_rng(0)
    t, y, ahead = np.sort(rng.uniform(0, 4, 25)), rng.standard_normal(25), np.linspace(4, 6, 9)
    p = np.log([1.7, 0.9, 0.3, 1.1])
    K = 1.7 * RBF(0.9)(t[:, None]) * np.cos(2 * np.pi * np.abs(t[:, None] - t) / 1.1) + 0.09 * np.eye(25)
    reference = 0.5 * y @ np.linalg.solve(K, y) + 0.5 * np.linalg.slogdet(K)[1] + 12.5 * np.log(2 * np.pi)
    assert np.isclose(rhythm.minus_log_likelihood(p, "wave", t, y), reference, rtol=1e-6)
    even = np.arange(40) / 10
    truth = lambda x: np.cos(2 * np.pi * x / 0.9 + 0.4)
    noisy = truth(even) + 0.02 * rng.standard_normal(40)
    assert S.relative_error(rhythm.forecast("wave", even, noisy, ahead), truth(ahead)) < 0.1 < 0.8 < S.relative_error(rhythm.forecast("smooth", even, noisy, ahead), truth(ahead))


def test_friction_can_be_kept_from_going_below_zero():
    t = np.arange(40) / 10
    y = np.exp(0.2 * t) * np.cos(6 * t)                                   # a swing that grows
    assert S.least_squares_fit(t, y, (4, 9), 1.0)[0] == pytest.approx(-0.2, abs=1e-6)
    assert S.least_squares_fit(t, y, (4, 9), 1.0, friction_from=0.0)[0] == pytest.approx(0, abs=1e-6)


def test_springs_have_the_friction_they_state():
    """The first swing loses about 1 - exp(-2 pi zeta) for ordinary friction, 4 f/w^2 for dry friction, and square drag starts like ordinary friction of the same zeta."""
    for seed in range(5):
        right, square, dry = (S.make(k, seed) for k in ("right", "square", "dry"))
        assert 0.01 <= right.strength <= 0.05 and np.isclose(square.strength, 3 * np.pi * right.strength / 4) and right.omega == square.omega == dry.omega
        period = 2 * np.pi / right.omega
        top = lambda s, a, b: np.abs(S.motion(s, np.linspace(a, b, 4000) * period)).max()
        assert np.isclose(1 - top(right, 4, 5) / top(right, 3, 4), 1 - np.exp(-2 * np.pi * right.strength), rtol=0.02)
        assert np.isclose(top(dry, 1, 2) - top(dry, 2, 3), 4 * dry.strength, rtol=0.02) and 0.03 <= 4 * dry.strength <= 0.11
