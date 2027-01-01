"""One command for everything.  python reproduce.py quick   about 5 minutes: tests, and a small slice of each part against the saved results
                                python reproduce.py full    every number and figure from the raw data (hours)
                                python reproduce.py report  tables and charts again from the files in results/
                                python reproduce.py b       one part (a, b, c, d or e) from the raw data, then its tables
The dark cards are drawn by docs/draw/cards.py, which also needs pandoc and Chrome.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STOCKS = json.loads((HERE / "study" / "settings" / "sources.json").read_text("utf-8"))["stock_prices"]
RAW_STEPS = [
    "study/download.py",
    "study/part_d.py dev", "study/part_d.py run", "study/part_d.py picture", "study/part_d.py time",
    "study/part_a.py dev 1", "study/part_a.py dev 2", "study/part_a.py straight", "study/part_a.py run", "study/part_a.py integral",
    "study/part_b.py dev", "study/part_b.py published", "study/part_b.py run", "study/part_b.py harm",
    "study/part_c.py dev", "study/part_c.py run", "study/part_c.py study", "study/part_c.py real", "study/part_c.py rhythm",
    *(["study/part_e_data.py", "study/part_e.py dev"] if STOCKS else []), "study/part_e.py run", *(["study/part_e.py leak"] if STOCKS else []),
    "tests/mutation.py"]
REPORT_STEPS = ["study/part_a.py report", "study/part_b.py report", "study/part_c.py report", "study/part_c.py picture", "study/part_e.py report",
                "study/hypotheses.py", "docs/draw/figures.py", "docs/draw/render.py"]

# These steps summarise the raw runs, which are too large to share. Without them the summaries in results/ are used as they are.
RAW_RUNS = {"study/part_a.py report": "data/models/a_2_0.npz", "study/part_b.py report": "data/cache/cifar/index.npy", "study/part_e.py report": "data/models/e_guesses.npz"}


def step(*command: str) -> None:
    begin = time.time()
    print("->", " ".join(command), flush=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONUTF8": "1", "WORKERS": os.environ.get("WORKERS", str(max(1, (os.cpu_count() or 2) // 2)))}
    code = subprocess.run([sys.executable, *command], cwd=HERE, env=env).returncode
    if code:
        raise SystemExit(f"stopped: {' '.join(command)} ended with {code}")
    print(f"   {time.time() - begin:.0f} s", flush=True)


def main(what: str) -> None:
    if what == "quick":
        step("-m", "pytest", "-q")
        step("study/quick.py")
        return
    steps = [*(RAW_STEPS if what != "report" else ()), *REPORT_STEPS]
    if len(what) == 1:
        steps = [s for s in steps if s.startswith((f"study/part_{what}", "study/download.py"))]
    for command in steps:
        if what == "report" and command in RAW_RUNS and not (HERE / RAW_RUNS[command]).exists():
            print("--", command, "skipped: raw runs not present, the summary in results/ is used", flush=True)
            continue
        step(*command.split())


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("quick", "full", "report", *"abcde"):
        raise SystemExit(__doc__)
    main(sys.argv[1])
