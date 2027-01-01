import numpy as np

from fiveideas.stats import bootstrap, bootstrap_nested, crossing


def test_crossing_between_before_and_never():
    x, y = [1, 2, 4], [0.0, 1.0, 2.0]
    assert crossing(x, y, 1.5) == 3.0
    assert crossing(x, y, -1.0) == 1.0
    assert crossing(x, y, 2.5) == float("inf")


def test_bootstrap_interval_has_the_width_of_the_standard_error():
    data = np.random.default_rng(0).standard_normal(400)
    value, low, high = bootstrap(lambda r: data[r].mean(), 400)
    assert value == data.mean()
    assert abs((high - low) / (2 * 1.96 * data.std() / 20) - 1) < 0.1


def test_blocks_widen_the_interval_when_neighbours_agree():
    data = np.repeat(np.random.default_rng(1).standard_normal(50), 20)
    single = bootstrap(lambda r: data[r].mean(), 1000)
    blocks = bootstrap(lambda r: data[r].mean(), 1000, block=20)
    assert (blocks[2] - blocks[1]) > 2.5 * (single[2] - single[1])


def test_nested_interval_counts_the_runs_too():
    rng = np.random.default_rng(2)
    runs = rng.standard_normal(5) * 3
    table = runs[:, None] + rng.standard_normal((5, 1000)) * 0.1
    value, low, high = bootstrap_nested(lambda r, q: np.mean([table[k][r].mean() for k in q]), 1000, 5)
    assert np.isclose(value, table.mean())
    assert 0.6 < (high - low) / (2 * 1.96 * runs.std() / np.sqrt(5)) < 1.2


def test_a_block_is_a_run_of_neighbours_and_wraps_around():
    seen = []
    bootstrap(lambda r: seen.append(r) or 0.0, 100, draws=50, block=10)
    for rows in seen[:-1]:
        runs = rows.reshape(10, 10)
        assert np.array_equal((runs - runs[:, :1]) % 100, np.tile(np.arange(10), (10, 1)))
    assert len({tuple(r) for r in seen}) > 40 and np.array_equal(seen[-1], np.arange(100))
