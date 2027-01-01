import numpy as np
import pytest
from scipy.stats import norm

from fiveideas import stocks as S
from fiveideas import walk as W


def market(edge=0.0, days=1500, stocks=30, seed=0):
    """Made-up prices. With an edge, a fall is likelier to be followed by a rise."""
    rng = np.random.default_rng(seed)
    r = np.zeros((days, stocks))
    for t in range(1, days):
        r[t] = 0.02 * (rng.standard_normal(stocks) - edge * np.sign(r[t - 1]))
    dates = np.datetime64("2000-01-03") + np.arange(days)
    volume = np.exp(rng.standard_normal((days, stocks)))
    return S.Panel(dates, np.arange(stocks), r.astype("f4"), None, volume.astype("f4"), np.ones_like(r, dtype=bool))


def test_features_do_not_see_the_future():
    p = market()
    F, names = S.features(p)
    changed = p._replace(ret=np.vstack([p.ret[:1000], p.ret[1000:] * -3]), volume=np.vstack([p.volume[:1000], p.volume[1000:] * 9]))
    G, _ = S.features(changed)
    assert np.array_equal(F[:1000], G[:1000], equal_nan=True) and not np.array_equal(F[1000], G[1000], equal_nan=True)
    assert F.shape[2] == len(names)


def test_choice_of_stocks_uses_only_the_year_before():
    rng = np.random.default_rng(1)
    years = np.repeat([2001, 2002, 2003], 250)
    dollars = np.exp(rng.standard_normal((750, 40)))
    dollars[:100, 4] = np.nan                             # too few days in 2001
    dollars[:250, 4] *= 1e6
    first = S.choose(dollars, years, 10)
    later = dollars.copy()
    later[250:] = rng.permutation(later[250:].T).T * 7
    assert np.array_equal(first[2002], S.choose(later, years, 10)[2002])
    assert not np.array_equal(first[2003], S.choose(later, years, 10)[2003])
    assert 4 not in first[2002] and set(first) == {2002, 2003} and len(first[2002]) == 10


def test_a_later_split_does_not_change_the_choice():
    """After a 100 for 1 split the file shows all earlier prices divided by 100 and all earlier share counts multiplied by 100."""
    def file(factor):
        lines = [f"2020-01-{d:02d},{50 / factor},{50 / factor},{50 / factor},{50 / factor},{50 / factor},{200 * factor}" for d in range(2, 9)]
        return S._one_file(("date,open,high,low,close,adj close,volume\n" + "\n".join(lines)).encode())
    assert np.allclose(file(1)["dollars"], file(100)["dollars"])


def test_adjusted_prices_remove_a_split():
    raw = b"date,open,high,low,close,adj close,volume\n2020-01-03,51,52,49,50,49,200\n2020-01-02,98,101,97,100,49,100\n"
    t = S._one_file(raw)
    assert list(t["close"]) == [49, 49] and np.isclose(t["open"].iloc[1], 51 * 49 / 50) and list(t["dollars"]) == [10000, 10000]


@pytest.mark.parametrize("model,settings", [("net", {"epochs": 5, "batch": 500}), ("trees", {"smallest": 50})])
def test_walk_finds_a_planted_edge_and_none_where_there_is_none(model, settings):
    for edge, found in ((0.25, True), (0.0, False)):
        p = market(edge)
        F, _ = S.features(p)
        nxt, years = S.tomorrow(p), S.years_of(p.days)
        q, share = W.forward(F, nxt, p.member, years, 2003, model, 2, settings)
        now = nxt[years == 2003]
        known = np.isfinite(now)
        right = np.mean((q[known] > 0.5) == (now[known] > 0))
        assert (right > 0.56) == found and 0.45 < share < 0.55


def test_training_never_uses_the_test_year():
    p = market(0.2)
    F, _ = S.features(p)
    years = S.years_of(p.days)
    nxt = S.tomorrow(p)
    a = W.forward(F, nxt, p.member, years, 2003, "trees", 2, {"smallest": 50})[0]
    other = nxt.copy()
    other[np.flatnonzero(years == 2003)[0] - 1:] *= -1    # the last row of 2002 already holds the first return of 2003
    assert np.array_equal(a, W.forward(F, other, p.member, years, 2003, "trees", 2, {"smallest": 50})[0], equal_nan=True)


def test_money_by_hand():
    p = np.array([[0.6, 0.4], [0.6, 0.7], [0.2, 0.3]])
    member, nxt = np.ones((3, 2), bool), np.array([[0.1, 0.5], [0.1, -0.2], [0.3, 0.3]])
    w = W.positions(p, member, "up")
    assert np.allclose(w, [[0.5, 0], [0.5, 0.5], [0, 0]])
    gross, traded = W.daily_money(w, nxt)
    assert np.allclose(gross, [0.05, -0.05, 0]) and np.allclose(traded, [0.5, 0.5, 1.0])
    base, base_traded = W.daily_money(W.positions(p, member, "all"), nxt)
    c = W.even_cost(gross, traded, base, base_traded, 0.5)
    assert np.isclose((gross - c * traded).mean(), 0.5 * (base - c * base_traded).mean())
    many = np.tile(np.arange(10) / 10, (2, 1))
    assert np.array_equal(np.flatnonzero(W.positions(many, np.ones((2, 10), bool), "best")[0]), [8, 9])


def test_holm_by_hand():
    assert W.holm(np.array([0.04, 0.001, 0.02, 0.5])).tolist() == [False, True, False, False]


def test_largest_by_luck_accounts_for_the_number_of_columns_and_for_moving_together():
    rng = np.random.default_rng(3)
    alone = rng.standard_normal((2000, 100))
    together = np.repeat(rng.standard_normal((2000, 1)), 100, axis=1) + 1e-3 * alone
    high, low = (W.largest_by_luck(D, 1000, 10, np.random.default_rng(4)) for D in (alone, together))
    assert abs(high - norm.ppf(0.95 ** (1 / 100))) < 0.35 and abs(low - norm.ppf(0.95)) < 0.35
    mean, error = W.mean_and_error(alone)
    assert np.allclose(error, 1 / np.sqrt(2000), rtol=0.25)


def test_opening_to_opening_by_hand_and_wrong_openings():
    close = np.array([[10.0], [11], [12], [12], [13]])
    opening = np.array([[10.0], [10.5], [11.5], [0.04], [12.5]])       # the fourth opening is an error
    before = np.vstack([[np.nan], close[:-1]])
    p = S.Panel(None, None, close / before - 1, opening / before - 1, None, np.ones((5, 1), bool))
    got, dropped = S.opening_to_opening(p)
    assert dropped == 1 and np.isclose(got[0, 0], 11.5 / 10.5 - 1) and np.all(np.isnan(got[1:]))


def test_buy_and_hold_drifts_within_a_year():
    nxt = np.array([[1.0, 0.0], [0.5, 0.0], [0.0, 0.1]])
    years, member = np.array([2001, 2001, 2002]), np.ones((3, 2), bool)
    got = W.hold_through(nxt, member, years)
    assert np.allclose(got, [0.5, (3 + 1) / (2 + 1) - 1, 0.05])     # the riser weighs more on the second day; equal shares again in the new year


def test_standard_error_counts_that_neighbouring_days_agree():
    days = np.repeat(np.random.default_rng(5).standard_normal((400, 50)), 5, axis=0)       # each value stands for five days
    error = W.mean_and_error(days, lag=5)[1]
    assert 1.6 < np.mean(error * np.sqrt(2000)) < 2.3                                       # true factor: square root of 5; without the neighbours: 1
