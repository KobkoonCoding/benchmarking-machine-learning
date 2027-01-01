"""Where files live, how results are written, and how repeats run side by side."""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))
SETTINGS = ROOT / "study" / "settings"


def stock_prices() -> bool:
    """Whether part E covers single stocks beside the 49 industry portfolios. Prices of single stocks are not distributed."""
    return json.loads((SETTINGS / "sources.json").read_text("utf-8"))["stock_prices"]


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(f"{float(value):.6g}") if np.isfinite(value) else None
    return value


def save_json(name: str, value, folder: Path | None = None) -> None:
    folder = folder or RESULTS
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(_plain(value), indent=1) + "\n", "utf-8")


def load_json(name: str, folder: Path | None = None):
    return json.loads(((folder or RESULTS) / f"{name}.json").read_text("utf-8"))


def side_by_side(function, items, workers: int | None = None) -> list:
    """Results in the order of the items. Start the program with one thread for each worker (see reproduce.py)."""
    workers = workers or int(os.environ.get("WORKERS", "4"))
    if workers == 1:
        return [function(i) for i in items]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(function, items))
