"""A small slice of every part, computed again and compared with the saved results. Needs no download of prices."""
from __future__ import annotations

import sys

import numpy as np

import part_b
import part_c
import part_d
from fiveideas import ppca, vae
from fiveideas.common import RESULTS, SETTINGS, load_json
from fiveideas.data import pictures


def check(name: str, now: float, saved: float, allowed: float) -> bool:
    good = abs(now - saved) <= allowed
    print(f"{'ok  ' if good else 'DIFFERENT'} {name}: now {now:.4f}, saved {saved:.4f}", flush=True)
    return good


def main() -> int:
    good = []
    test, _ = pictures("fashion", "t10k")
    X = vae.dequantise(test, np.random.default_rng(1))
    s = ppca.spectrum(vae.dequantise(pictures("fashion")[0], np.random.default_rng(0)))
    a = load_json("a")
    good.append(check("A, likelihood of 10 straight numbers", ppca.log_likelihood(s, 10, X).mean(), a["straight"]["log_likelihood"][9], 0.01))
    kept = np.load(RESULTS / "a_pictures.npz")
    model = vae.Autoencoder(784, 2, tuple(int(h) for h in kept["hidden"]))
    decoded = model.decoder.activations(kept["decoder"].astype(np.float32), kept["codes"])[-1]
    good.append(check("A, error of the pictures rebuilt from two numbers", float(np.mean((decoded - X) ** 2)), a["autoencoder"]["2"]["square_by_seed"][int(kept["seed"])], 2e-4))
    part_b.prepare("digits")
    saved = {(r["set"], r["n"], r["draw"]): r["right"] for r in load_json("b_draws")}
    rows = part_b.chunk_of_draws(("digits", 50, range(5)))
    for m in ("spreading", "kernel"):
        good.append(check(f"B, digits, 50 labels, {m}, 5 draws", np.mean([r["right"][m] for r in rows]), np.mean([saved["digits", 50, k][m] for k in range(5)]), 0.003))
    spring = part_c.one_spring(("right", 1000))
    before = next(r for r in load_json("c_springs") if (r["kind"], r["seed"]) == ("right", 1000))
    for m in ("least_squares", "taught"):
        good.append(check(f"C, forecast error of one spring, {m}", spring[m], before[m], 0.02 * max(before[m], 0.05)))
    settings = load_json("d", SETTINGS)
    seed = part_d.one_seed((10, settings["rate"], settings["epochs"], 50))
    old = load_json("d")["seeds"][0]
    good.append(check("D, share of the path in the plane", seed["share_path"], old["share_path"], 1e-4))
    good.append(check("D, directions that lead down", seed["downhill_directions"], old["downhill_directions"], 5))
    print("Part E needs the downloaded prices: python reproduce.py e")
    return 0 if all(good) else 1


if __name__ == "__main__":
    sys.exit(main())
