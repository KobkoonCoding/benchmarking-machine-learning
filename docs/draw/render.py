"""Fill the numbers into the texts: docs/templates/*.md -> README.md, docs/DETAILS.md, docs/PROTOCOL.md.

In a template, {{ expression | format }} is evaluated with the result files as variables: a, b, c, d, e, straight, published, timing, survivors, mutation, hypotheses.
Text between <!--stocks--> and <!--industries--> is used when study/settings/sources.json allows the stock prices, text between <!--industries--> and <!--end--> when not.
A value with an interval [value, low, high] can be written with {{ ci(expression) | .1f }}.
`render.py --check` fails if a written text no longer agrees with its template and the result files.
"""
from __future__ import annotations

import re
import sys

import numpy as np

from fiveideas.common import RESULTS, ROOT, load_json, stock_prices

FILES = {"a": "a", "b": "b", "c": "c", "d": "d", "e": "e", "straight": "a_straight", "published": "b_published", "timing": "d_timing", "survivors": "e_survivors", "mutation": "mutation", "hypotheses": "hypotheses", "dev_a": "dev_a2", "dev_e": "dev_e", "real": "c_real"}
PLACES = {"README.md": ROOT / "README.md", "DETAILS.md": ROOT / "docs" / "DETAILS.md", "PROTOCOL.md": ROOT / "docs" / "PROTOCOL.md", "GUIDE_TH.md": ROOT / "GUIDE_TH.md", "REPORT.md": ROOT / "docs" / "REPORT.md"}
SHOWN = "stocks" if stock_prices() else "industries"


class Interval(list):
    def __format__(self, how: str) -> str:
        if self[0] is None:
            return "not reached"
        value, low, high = ("not reached" if v is None else format(v, how) for v in self)
        return f"{value} [{low} to {high}]"


def ci(v, scale: float = 1.0) -> Interval:
    return Interval(None if x is None else x * scale for x in v)


def least(v, tried: str) -> str:
    """An exchange rate for the text: the rounded value, or "more than" the largest amount tried."""
    return f"more than {tried}" if v[0] is None else str(round(v[0]))


def picture_error() -> dict[str, float]:
    """Forecast error of the one spring in the pictures, relative to its motion."""
    c = load_json("c_picture")
    ahead, truth = np.array(c["times"]) >= 4 * c["period"], np.array(c["truth"])
    return {m: float(np.sqrt(np.mean((np.array(c[m]) - truth)[ahead] ** 2) / np.mean(truth[ahead] ** 2))) for m in ("taught", "plain", "least_squares")}


def hypothesis_table() -> str:
    return "\n".join(f"| {r['name']} | {r['hypothesis']} | {r['found']} | {'yes' if r['supported'] else 'no'} |" for r in load_json("hypotheses")["rows"])


def names() -> dict:
    return {k: load_json(f) for k, f in FILES.items() if (RESULTS / f"{f}.json").exists()} | {"shown": SHOWN, "picture_error": picture_error(), "hypothesis_table": hypothesis_table(), "ci": ci, "least": least, "format": format, "float": float, "np": np, "min": min, "max": max, "sum": sum, "abs": abs, "round": round, "len": len}


def fill(text: str, values: dict) -> str:
    def one(match: re.Match) -> str:
        expression, _, how = match[1].rpartition("|") if "|" in match[1] else (match[1], "", "")
        return format(eval(expression.strip(), {"__builtins__": {}, **values}), how.strip())  # our own templates only
    text = re.sub(r"<!--stocks-->(.*?)<!--industries-->(.*?)<!--end-->", lambda m: m[1 if SHOWN == "stocks" else 2], text, flags=re.S)
    return re.sub(r"\{\{(.+?)\}\}", one, text)


if __name__ == "__main__":
    values, wrong = names(), []
    for name, place in PLACES.items():
        source = ROOT / "docs" / "templates" / name
        if not source.exists():
            continue
        text = fill(source.read_text("utf-8"), values)
        if "--check" in sys.argv:
            wrong += [name] if place.read_text("utf-8") != text else []
        else:
            place.write_text(text, "utf-8", newline="\n")
            print("written:", place.relative_to(ROOT))
    if wrong:
        raise SystemExit(f"out of date: {wrong}")
