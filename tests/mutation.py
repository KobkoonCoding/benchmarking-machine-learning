"""Mutation test: change one line at a time in a copy of the code and check that the tests detect it. Usage: mutation.py"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fiveideas.common import ROOT, save_json

MUTANTS = [  # file, original, changed, tests that cover it
    ("net.py", "delta = delta * self.slope(a[k])", "delta = delta * 1.0", "test_net"),
    ("net.py", "+ back * self.bend(a[k]) * z_dot[k]", "", "test_net"),
    ("optim.py", "size * new_m[p] / (np.sqrt(new_s[p] / (1 - self.beta2**k))", "size * new_m[p] / (np.sqrt(new_s[p])", "test_net"),
    ("surface.py", "r * np.linalg.norm(theta[g]) / np.linalg.norm(r)", "r / np.linalg.norm(r)", "test_surface"),
    ("vae.py", "to_l = 0.5 * to_code * spread * noise", "to_l = to_code * spread * noise", "test_vae"),
    ("evidence.py", "0.5 * np.sum(e * e + l - z * z, axis=1)", "0.5 * np.sum(e * e - z * z, axis=1)", "test_vae"),
    ("evidence.py", "+ 2 * np.log(spacing)", "+ np.log(spacing)", "test_vae"),
    ("ppca.py", "s2 = s.values[k:].mean()", "s2 = s.values[k:].max()", "test_vae"),
    ("labels.py", "B[here, columns] -= B[here, columns].mean(axis=0)", "pass", "test_labels"),
    ("labels.py", "alpha * (scale @ W @ scale)", "alpha * (scale @ scale @ W)", "test_labels"),
    ("labels.py", "free[rows] = False", "pass", "test_labels"),
    ("spring.py", "return 2 * p[0], p[1] ** 2 + p[0] ** 2", "return p[0], p[1] ** 2 + p[0] ** 2", "test_spring"),
    ("spring.py", "return 2 * p[0], p[1] ** 2 + p[0] ** 2", "return 2 * p[0], p[1] ** 2", "test_spring"),
    ("physics_net.py", "slope * ddz - 2 * a * slope * dz * dz", "slope * ddz", "test_spring"),
    ("physics_net.py", "(ddu / half**2 + mu * du / half", "(ddu / half**2 + mu * du", "test_spring"),
    ("stocks.py", "before = years == year - 1", "before = years == year", "test_stocks"),
    ("stocks.py", 'np.vstack([np.full((k, r.shape[1]), np.nan), r[:len(r) - k]]) / wild', 'np.vstack([r[k:], np.full((k, r.shape[1]), np.nan)]) / wild', "test_stocks"),
    ("walk.py", "(years < test_year))[:-1]", "(years < test_year))", "test_stocks"),
    ("walk.py", "if p[i] > level / (len(p) - k)", "if p[i] > level", "test_stocks"),
    ("walk.py", "E = np.nan_to_num(D - mean)\n    running", "E = np.nan_to_num(D)\n    running", "test_stocks"),
    ("walk.py", "np.concatenate([[1.0], worth[:-1]])", "np.concatenate([[1.0], worth[1:]])", "test_stocks"),
    ("stocks.py", "wrong = np.isfinite(gap) &", "wrong = np.isinf(gap) &", "test_stocks"),
    ("evidence.py", "+ np.log(cell) + np.linalg.slogdet(to_z)[1])", "+ np.log(cell))", "test_vae"),
    ("stats.py", "rows = ((first[:, None] + np.arange(block)) % n)", "rows = ((first[:, None] + 0 * np.arange(block)) % n)", "test_stats"),
]


def run(number: int) -> dict:
    file, right, wrong, tests = MUTANTS[number]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        copy = Path(folder)
        shutil.copytree(ROOT / "src", copy / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
        shutil.copytree(ROOT / "tests", copy / "tests", ignore=shutil.ignore_patterns("__pycache__"))
        target = copy / "src" / "fiveideas" / file
        text = target.read_text("utf-8")
        if text.count(right) < 1:
            raise ValueError(f"line not found in {file}: {right}")
        target.write_text(text.replace(right, wrong, 1), "utf-8")
        env = {**os.environ, "PYTHONPATH": str(copy / "src"), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        found = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", f"tests/{tests}.py"], cwd=copy, env=env, capture_output=True, text=True)
    detected = found.returncode == 1 and " failed" in found.stdout
    print(("detected" if detected else "MISSED  "), file, "|", wrong.splitlines()[0] if wrong else "(line removed)", flush=True)
    return {"file": file, "original": right, "changed": wrong, "detected": detected}


if __name__ == "__main__":
    with ThreadPoolExecutor(int(os.environ.get("WORKERS", "4"))) as pool:
        rows = list(pool.map(run, range(len(MUTANTS))))
    save_json("mutation", {"mutants": len(rows), "detected": sum(r["detected"] for r in rows), "rows": rows})
    sys.exit(0 if all(r["detected"] for r in rows) else 1)
