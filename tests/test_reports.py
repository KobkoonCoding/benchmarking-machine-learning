"""The code between raw results and reported numbers, on made-up cases with answers known in advance."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "study"))
import part_b  # noqa: E402
import part_c  # noqa: E402
import part_e  # noqa: E402
import hypotheses  # noqa: E402
from fiveideas import stocks  # noqa: E402
from fiveideas.common import stock_prices  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_part_c_report(monkeypatch):
    """Plain error 1/(1+m) x 10%, taught error 1/33 of the same unit: the plain network needs exactly m = 32. Least squares is a tenth worse than the network."""
    rng = np.random.default_rng(0)
    springs = []
    for seed in part_c.HELD:
        unit = np.exp(0.1 * rng.standard_normal())
        for kind in part_c.KINDS:
            springs.append({"kind": kind, "seed": seed, "least_squares": 1.1 * unit / 33, "taught": unit / 33, "taught_constants_solved": unit, "plain": {str(m): unit / (1 + m) for m in part_c.EXTRA},
                            "mu": {"least_squares": 1.1, "taught": 0.9, "truth": 1.0 if kind == "right" else None}, "k": {"least_squares": 2.0, "taught": 2.04, "truth": 2.0}})
    study = [{"seed": i, "best_possible": [1, 1], "least_squares": [4 + (-1) ** i, 400 + 2 * (-1) ** i], "least_squares_curve": 1, "network_1": [4 + 3 * (-1) ** i, 401], "network_1_curve": 1, "network_1_finished": i > 0} for i in range(40)]
    real = [{"least_squares": 0.1, "taught": 0.2 if i < 11 else 0.05, "plain": 1, "neighbouring_errors_correlation": 0, "neighbouring_used_errors_correlation": 0} for i in range(15)]
    real = [{**r, "least_squares_friction_not_negative": 0.1 if i < 12 else 0.3} for i, r in enumerate(real)]
    rhythm = [{"kind": s["kind"], "seed": s["seed"], "smooth": s["plain"], "wave": {str(m): s["taught"] * 33 / (17 + m) for m in part_c.EXTRA}} for s in springs]
    kept = {}
    monkeypatch.setattr(part_c, "load_json", lambda name, *_: {"c_springs": springs, "c_study": study, "c_real": real, "c": {}, "c_rhythm": rhythm}[name])
    monkeypatch.setattr(part_c, "save_json", lambda name, value, *_: kept.update({name: value}))
    part_c.report()
    c = kept["c"]
    assert c["kinds"]["right"]["readings_replaced"][0] == pytest.approx(32)
    assert c["kinds"]["dry"]["least_squares_over_taught"]["median_ratio"] == pytest.approx((1.1, 1.1, 1.1)) and c["kinds"]["all"]["least_squares_over_taught"]["first_is_better"][0] == 0
    assert c["kinds"]["right"]["readings_replaced_against"]["wave"][0] == pytest.approx(16) and c["real"]["better_with_friction_not_negative"] == 11
    assert c["kinds"]["right"]["friction_error_percent"]["taught"][0] == pytest.approx(-10) and c["kinds"]["all"]["k_error_percent"]["taught"][0] == pytest.approx(2)
    assert c["study"]["network_1"]["error_mu_over_least_squares"][0] == pytest.approx(3) and c["study"]["network_1"]["error_k_over_least_squares"][0] == pytest.approx(0.5)
    assert c["study"]["network_1"]["not_finished"] == 1 and c["real"]["least_squares_better"] == 11 and c["kinds"]["all"]["springs"] == 300
    # the three kinds of one seed are one case: their joint interval is as wide as that of a single kind
    width = {k: np.subtract(*c["kinds"][k]["median_error"]["taught"][:0:-1]) for k in ("right", "all")}
    assert width["all"] == pytest.approx(width["right"], rel=1e-9)


def test_part_b_report(monkeypatch):
    """Labels only: 50, 60, ..., 110% of a scale; label spreading has the accuracy that labels only reach with 100 labels when it has 50."""
    alone = dict(zip(part_b.LONGER, (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)))
    rows = []
    for which in part_b.HELD_OUT:
        for n in part_b.LONGER:
            for k in range(part_b.DRAWS):
                shift = 0.001 * (k % 5)
                right = {"logistic": alone[n] + shift, "kernel": alone[n] - 0.1, "nearest": 0.1}
                if n <= 500:
                    right |= {"spreading": (0.65 if n == 50 else 0.4) + shift, "laplace": 0.2, "poisson": 0.2, "self": 0.2}
                inside = {"spreading": 0.9 if k < 25 else 0.1, "logistic": 0.5, "kernel": 0.4, "nearest": 0.3} if 50 <= n <= 500 else None
                rows.append({"set": which, "n": n, "draw": k, "right": right, "inside": inside})
    harm = [{"kind": kind, "amount": a, "draw": k, "agreement": 1 - a / 10, "right": {"spreading": 0.9 - a / 10, "logistic": 0.7, "kernel": 0.6, "nearest": 0.5}}
            for kind in ("wrong_links", "unequal") for a in range(5) for k in range(part_b.DRAWS)]
    kept = {}
    monkeypatch.setattr(part_b, "load_json", lambda name, *_: {"b": {"spreading": {"k": 5}}, "b_draws": rows, "b_harm": harm}[name])
    monkeypatch.setattr(part_b, "save_json", lambda name, value, *_: kept.update({name: value}))
    monkeypatch.setattr(part_b, "load", lambda which: {"y": np.zeros(20, int), "index": np.zeros((20, 9), int)})
    part_b.report()
    digits = kept["b"]["sets"]["digits"]
    assert digits["labels_replaced"][50][0] == pytest.approx(100) and digits["best_labels_only"][50] == "logistic"
    assert digits["gain"][50][0] == pytest.approx(0.05) and digits["gain"][500][0] == pytest.approx(-0.35)
    assert digits["rule"][50]["right_side"][0] == pytest.approx(0.25) and digits["rule"][50]["accuracy_lost"] == pytest.approx(0.75 * 0.05) and digits["rule"][50]["picks_spreading"] == 0.25
    assert kept["b"]["harm"]["agreement_where_gain_is_zero"] == pytest.approx(0.8)


def test_part_e_report_on_a_made_up_market(monkeypatch):
    """Two stocks, 300 days in the held-out years. The model says 'down' for stock 2, which falls on two days out of three."""
    days = np.datetime64("2013-01-01") + np.arange(300)
    nxt = np.stack([np.full(300, 0.01), np.where(np.arange(300) % 3 == 0, 0.02, -0.01)], axis=1)
    p = stocks.Panel(days, np.array(["1", "2"]), nxt, None, None, np.ones((300, 2), bool))
    monkeypatch.setattr(part_e, "HELD_YEARS", [2013])
    monkeypatch.setattr(part_e, "market", lambda which: (p, None, nxt, np.full(300, 2013)))
    z = {"stocks_net_2013": np.tile([0.6, 0.4], (300, 1)), "stocks_net_2013_share": 0.5}
    out, course, better = part_e.examine("stocks", "net", z)
    assert out["accuracy"][0] == pytest.approx((1 + 2 / 3) / 2) and out["always_up"][0] == pytest.approx((1 + 1 / 3) / 2) and out["better_than_always_up"][0] == pytest.approx(1 / 6)
    assert out["says_up"] == 0.5 and out["guesses"] == 600 and out["log_loss_gain_over_base_rate"][0] == pytest.approx((np.log(1.2) + 2 / 3 * np.log(1.2) + 1 / 3 * np.log(0.8)) / 2)
    up = out["money"]["same_close"]["up"]
    assert up["money_invested"] == 0.5 and up["before_costs"]["return_per_year"] == pytest.approx(0.005 * 252)
    assert up["traded_each_day"] == pytest.approx(0.5 / 300) and up["after_costs"]["return_per_year"] == pytest.approx(252 * (0.005 - part_e.COST * 0.5 / 300))
    assert set(np.unique(better[:, 1])) == {-1, 1} and np.all(better[:, 0] == 0)


@pytest.mark.skipif(not (RESULTS / "a.json").exists(), reason="needs the result files")
def test_hypotheses_turn_at_the_stated_limits(monkeypatch):
    files = {n: json.loads((RESULTS / f"{n}.json").read_text("utf-8")) for n in ("a", "a_straight", "b", "b_published", "c", "d", "e")}
    monkeypatch.setattr(hypotheses, "load_json", lambda name: files[name])

    def held(change):
        kept = copy.deepcopy(files)
        change(files)
        out = {n: h for n, _, h, _ in hypotheses.gather()}
        files.clear()
        files.update(kept)
        return out

    def put(path, value):
        def change(f):
            *way, last = path
            for key in way:
                f = f[key]
            f[last] = value
        return change

    market = "stocks" if stock_prices() else "industries"
    cases = [("A2", ("a", "autoencoder", "2", "straight_numbers_by_likelihood"), [9.9, 9, 11], [10.0, 9, 11]), ("A2", ("a", "autoencoder", "2", "straight_numbers_by_likelihood"), [9.9, 9, 11], [None, None, None]),
             ("B2", ("b", "sets", "digits", "labels_replaced", "50"), [99, 90, 110], [100, 90, 110]), ("B3", ("b", "sets", "cifar", "gain", "200"), [-0.1, -0.2, 0.001], [-0.1, -0.2, -0.001]),
             ("C1", ("c", "study", "network_1", "error_mu_over_least_squares"), [1.2, 0.99, 1.5], None), ("C4", ("c", "real", "least_squares_better"), 9, 10),
             ("D2", ("d", "mean_and_interval", "share_path"), [0.97, 0.9, 1], [0.95, 0.9, 1]), ("E1", ("e", market, "net", "better_than_always_up"), [0.0, -0.01, 0.011], [0.0, -0.01, 0.009])]
    for name, path, bad, good in cases:
        assert not held(put(path, bad))[name], (name, bad)
        if good is not None:
            assert held(put(path, good))[name], (name, good)
