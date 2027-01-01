"""Evaluate the hypotheses of the study on the result files. Writes results/hypotheses.json; the table stands in docs/DETAILS.md."""
from __future__ import annotations

from fiveideas.common import load_json, save_json, stock_prices


def show(v, digits=3) -> str:
    """A value with its interval."""
    if v[0] is None:
        return "never reached"
    top = "never" if v[2] is None else f"{v[2]:.{digits}f}"
    return f"{v[0]:.{digits}f} [{v[1]:.{digits}f}, {top}]"


def gather() -> list[tuple[str, str, bool | None, str]]:
    a, straight, b, table, c = load_json("a"), load_json("a_straight"), load_json("b"), load_json("b_published"), load_json("c")
    d, e = load_json("d"), load_json("e")
    if not stock_prices():
        e = {"stocks": e["industries"], "leak": None}
    two, twenty = a["autoencoder"]["2"], a["autoencoder"]["20"]
    digits, cifar = b["sets"]["digits"], b["sets"]["cifar"]
    network = c["study"]["network_1"]
    seeds, net = d["seeds"], e["stocks"]["net"]
    rule = [(w, n, r["right_side"][0]) for w, s in b["sets"].items() for n, r in s["rule"].items()]
    money = net["money"]["same_close"]
    right, wrong = c["kinds"]["right"], [c["kinds"][k] for k in ("square", "dry")]
    many = e["stocks"]["many_tests"]
    leak = {(r["split"], r["model"]): r["accuracy"] for r in e["leak"] or ()}
    k = two["straight_numbers_by_likelihood"]
    rows = [
        ("A1", "A linear autoencoder reaches the optimum of probabilistic PCA to 0.5 nats", max(r["short_by"] for r in straight) < 0.5, "short by " + ", ".join(f"{r['short_by']:.2f}" for r in straight) + " nats"),
        ("A2", "Two latent variables equal at least 10 components of probabilistic PCA", k[0] is None or k[0] >= 10, f"{show(k, 1)} by the training bound"),
        ("A3", "The kind of clothing is recognised from two numbers in under 75% of cases, from twenty in at least 80%", two["kind_right"][0] < 0.75 and twenty["kind_right"][0] >= 0.80, f"{100 * two['kind_right'][0]:.1f}% and {100 * twenty['kind_right'][0]:.1f}%"),
        ("B1", "Table 2 of Calder and others 2020 reproduced within 2 points", max(table[m]["largest_gap"] for m in ("laplace", "poisson")) < 2, "largest gap: Laplace {:.1f}, Poisson {:.1f} points".format(*(table[m]["largest_gap"] for m in ("laplace", "poisson")))),
        ("B2", "On digits, 50 labels with the unlabelled pictures are worth at least 100 labels", digits["labels_replaced"]["50"][0] is None or digits["labels_replaced"]["50"][0] >= 100, show(digits["labels_replaced"]["50"], 0) + " labels"),
        ("B3", "On CIFAR-10 pixels label spreading is worse from 100 labels on", all(cifar["gain"][n][2] < 0 for n in ("100", "200", "500")), "; ".join(f"{n} labels: {100 * cifar['gain'][n][0]:.1f} points" for n in ("100", "200", "500"))),
        ("B4", "Cross-validation inside the labels picks the better method in at least 80% of draws, for each set and 50 labels or more", min(r for *_, r in rule) >= 0.8, "; ".join(f"{w} {n}: {100 * r:.0f}%" for w, n, r in rule)),
        ("C1", "Over 200 noise draws of the public study least squares has the smaller typical error in both constants", network["error_mu_over_least_squares"][1] > 1 and network["error_k_over_least_squares"][1] > 1,
         f"network / least squares: friction {show(network['error_mu_over_least_squares'])}, stiffness {show(network['error_k_over_least_squares'])}"),
        ("C2", "Without the equation the forecast is worse than zero motion; with it the error is at least 5 times smaller", right["median_error"]["plain"][0] > 1 and right["plain_over_taught"]["median_ratio"][0] >= 5,
         f"error {right['median_error']['plain'][0]:.2f} without, {right['median_error']['taught'][0]:.3f} with; ratio {show(right['plain_over_taught']['median_ratio'], 1)}"),
        ("C3", "With a misspecified equation least squares has the smaller median error, for both kinds of friction", all(w["median_error"]["least_squares"][0] <= w["median_error"]["taught"][0] for w in wrong),
         "; ".join(f"{name}: {w['median_error']['least_squares'][0]:.3f} against {w['median_error']['taught'][0]:.3f}" for name, w in zip(("square drag", "dry friction"), wrong))),
        ("C4", "On the real spring least squares forecasts better than the network in at least 10 of 15 recordings", c["real"]["least_squares_better"] >= 10, f"{c['real']['least_squares_better']} of {c['real']['recordings']}"),
        ("D1", "After 500 steps our weights equal PyTorch's to 1e-10", max(s["apart_after_500"] for s in seeds) < 1e-10, f"largest difference {max(s['apart_after_500'] for s in seeds):.1e}"),
        ("D2", "The best plane shows less than 20 points more of the path than of a random walk (76%)", d["mean_and_interval"]["share_path"][0] - d["walk_theory"] < 0.20,
         f"{100 * d['mean_and_interval']['share_path'][0]:.1f}% against {100 * d['walk_theory']:.1f}%"),
        ("D3", "The Hessian has negative curvature at the end of training, and at least 90% of random planes show none", min(s["downhill_directions"] for s in seeds) > 0 and 1 - d["mean_and_interval"]["planes_showing_downhill"][0] >= 0.9,
         f"{d['mean_and_interval']['downhill_directions'][0]:.0f} of {seeds[0]['weights']} directions have negative curvature; {100 * (1 - d['mean_and_interval']['planes_showing_downhill'][0]):.1f}% of planes show none"),
        ("E1", "Accuracy is not above \"always up\": upper limit of the difference below 1 point", net["better_than_always_up"][2] < 0.01, f"{100 * net['better_than_always_up'][0]:.2f} [{100 * net['better_than_always_up'][1]:.2f}, {100 * net['better_than_always_up'][2]:.2f}] points"),
        ("E2", "After costs the strategy earns less than buy and hold, also per unit of risk", all(money["up"]["after_costs"][q] < money["buy_and_hold"][q] for q in ("return_per_year", "return_per_risk")),
         f"{100 * money['up']['after_costs']['return_per_year']:.1f}% a year against {100 * money['buy_and_hold']['return_per_year']:.1f}%; per risk {money['up']['after_costs']['return_per_risk']:.2f} against {money['buy_and_hold']['return_per_risk']:.2f}"),
    ]
    if not leak:
        return rows
    return rows + [
        ("E3", "With single stock-days shuffled at least 60%; with whole days not", leak["stock_days", "net"] >= 0.6 and leak["whole_days", "net"] < 0.6,
         f"network {100 * leak['stock_days', 'net']:.1f}% and {100 * leak['whole_days', 'net']:.1f}%; trees {100 * leak['stock_days', 'trees']:.1f}% and {100 * leak['whole_days', 'trees']:.1f}%"),
        ("E4", "After the correction at most 1% of the stocks beat \"always up\"", max(many["pass_after_holm"], many["pass_after_block_bootstrap"]) <= 0.01 * many["tests"], f"{many['pass_after_holm']} (Holm) and {many['pass_after_block_bootstrap']} (block bootstrap) of {many['tests']}; {many['pass_5_percent_uncorrected']} without correction, {many['expected_by_luck']:.0f} expected by luck"),
    ]


if __name__ == "__main__":
    rows = gather()
    save_json("hypotheses", {"supported": sum(r[2] for r in rows), "of": len(rows), "rows": [{"name": n, "hypothesis": h, "supported": s, "found": f} for n, h, s, f in rows]})
    print("\n".join(f"{n} {'supported' if s else 'not supported'}: {f}" for n, _, s, f in rows))
