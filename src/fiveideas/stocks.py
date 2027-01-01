"""Daily prices as tables (days x stocks), the choice of stocks for each year, and what is known at the close of a day."""
from __future__ import annotations

import io
import zipfile
from typing import NamedTuple

import numpy as np
import pandas as pd

from .common import ROOT, SETTINGS
from .data import fetch

CACHE = ROOT / "data" / "cache" / "stocks.npz"
CHOSEN, FIRST_YEAR, JUMP = 500, 1992, 0.8


class Panel(NamedTuple):
    days: np.ndarray            # dates
    names: np.ndarray
    ret: np.ndarray             # close to close, splits and dividends included; NaN where unknown
    gap: np.ndarray | None      # yesterday's close to today's opening
    volume: np.ndarray | None   # dollars traded
    member: np.ndarray          # chosen for this day's year


def _one_file(raw: bytes) -> pd.DataFrame:
    """Close and opening in adjusted prices, and dollars traded. Yahoo's close and volume are split-adjusted in opposite directions, so their product is right."""
    t = pd.read_csv(io.BytesIO(raw), usecols=["date", "open", "close", "adj close", "volume"], parse_dates=["date"]).drop_duplicates("date").set_index("date").sort_index()
    t = t[(t.index.year >= FIRST_YEAR - 2) & (t["close"] > 0) & (t["adj close"] > 0) & (t["open"] > 0)]
    return pd.DataFrame({"close": t["adj close"], "open": t["open"] * t["adj close"] / t["close"], "dollars": t["close"] * t["volume"]})


def choose(dollars: np.ndarray, years: np.ndarray, count: int = CHOSEN) -> dict[int, np.ndarray]:
    """For each year the `count` most traded stocks of the year before, among those with at least 200 days of trades in that earlier year.

    Money traded = price x number of shares does not change when prices are adjusted for later splits. The price alone does, so a
    filter on the price level would use information from the future."""
    chosen = {}
    for year in np.unique(years)[1:]:
        before = years == year - 1
        traded = np.where(np.nan_to_num(dollars[before]) > 0, dollars[before], np.nan)
        days = np.sum(np.isfinite(traded), axis=0)
        size = np.where(days >= 200, np.nansum(traded, axis=0) / np.maximum(days, 1), 0)
        best = np.argsort(-size, kind="stable")[:count]
        chosen[int(year)] = best[size[best] > 0]
    return chosen


def build_panel() -> dict:
    """Read the archive once and keep only stocks that are ever chosen. Returns counts of what was removed."""
    funds = set((SETTINGS / "funds.txt").read_text("utf-8").splitlines()[1:])
    archive = zipfile.ZipFile(fetch("prices/full_history.zip"))
    files = [f for f in archive.namelist() if f.startswith("full_history/") and f.lower().endswith(".csv")]
    tables, damaged = {}, 0
    for f in files:
        name = f.split("/")[-1][:-4].upper()
        if name in funds or name in tables:
            continue
        try:
            table = _one_file(archive.read(f))
        except (ValueError, KeyError):
            damaged += 1
            continue
        if len(table) > 250:
            tables[name] = table
    names = np.array(sorted(tables))
    days = pd.DatetimeIndex(sorted(set().union(*(t.index for t in tables.values()))))
    counts = pd.Series(0, index=days)
    for t in tables.values():
        counts[t.index] += 1
    days = days[(counts > 0.5 * counts.rolling(21, center=True, min_periods=1).median()) & (days.year >= FIRST_YEAR - 1)]  # exchange days only
    wide = {c: np.stack([tables[n][c].reindex(days).to_numpy(np.float64) for n in names], axis=1) for c in ("close", "open", "dollars")}
    years = days.year.to_numpy()
    chosen = choose(wide["dollars"], years)
    ever = np.unique(np.concatenate(list(chosen.values())))
    close, opening, dollars = (wide[c][:, ever] for c in ("close", "open", "dollars"))
    before = np.vstack([np.full(len(ever), np.nan), close[:-1]])
    member = np.zeros(close.shape, dtype=bool)
    for year, best in chosen.items():
        member[np.ix_(years == year, np.isin(ever, best))] = True
    ret, gap = close / before - 1, opening / before - 1
    jump, quiet = np.abs(ret) > JUMP, ~(dollars > 0)
    known = member & np.isfinite(ret)
    removed = {"files": len(files), "funds_left_out": len({f.split("/")[-1][:-4].upper() for f in files} & funds), "damaged_files": damaged, "stocks_ever_chosen": len(ever),
               "stock_days": int(known.sum()), "jumps_above_80_percent": int((known & jump).sum()), "days_without_trades": int((known & quiet).sum())}
    ret[jump | quiet], gap[jump | quiet] = np.nan, np.nan
    last_seen = np.array([np.flatnonzero(np.isfinite(close[:, j]))[-1] for j in range(len(ever))])
    ends = {}
    for year, best in chosen.items():
        mine = np.isin(ever, best)
        final = np.flatnonzero(years == year)[-1]
        ends[year] = {"chosen": int(mine.sum()), "series_ends_within_the_year": int(np.sum(last_seen[mine] < final - 5))}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, days=days.to_numpy().astype("datetime64[D]"), names=names[ever], ret=ret.astype("f4"), gap=gap.astype("f4"), volume=dollars.astype("f4"), member=member)
    return {"removed": removed, "endings": ends}


def stock_panel() -> Panel:
    d = np.load(CACHE, allow_pickle=False)
    return Panel(*(d[k] for k in Panel._fields))


def industry_panel() -> Panel:
    """49 industry portfolios of the Kenneth French library, value weighted, daily. Free of survivorship bias."""
    with zipfile.ZipFile(fetch("french/49_Industry_Portfolios_daily_CSV.zip")) as archive:
        text = archive.read(archive.namelist()[0]).decode("latin1").splitlines()
    first = next(i for i, l in enumerate(text) if l.startswith(",Agric"))
    last = next(i for i in range(first + 1, len(text)) if not text[i][:8].isdigit())
    table = pd.read_csv(io.StringIO("\n".join(text[first:last])), index_col=0)
    ret = table.to_numpy(np.float64)
    ret = np.where(ret <= -99, np.nan, ret / 100)
    days = pd.to_datetime(table.index.astype(str)).to_numpy().astype("datetime64[D]")
    keep = days >= np.datetime64(f"{FIRST_YEAR - 1}-01-01")
    return Panel(days[keep], np.array([c.strip() for c in table.columns]), ret[keep].astype("f4"), None, None, np.isfinite(ret[keep]))


def years_of(days: np.ndarray) -> np.ndarray:
    return days.astype("datetime64[Y]").astype(int) + 1970


def _mean_of_last(x: np.ndarray, n: int) -> np.ndarray:
    return pd.DataFrame(x).rolling(n, min_periods=max(2, n // 2)).mean().to_numpy()


def features(p: Panel) -> tuple[np.ndarray, list[str]]:
    """Table days x stocks x features. Row t uses nothing after the close of day t. Returns are measured in the stock's own recent volatility."""
    r = p.ret.astype(np.float64)
    wild = np.sqrt(_mean_of_last(r * r, 63)) + 1e-4
    crowd = np.where(p.member, r, np.nan)
    with np.errstate(invalid="ignore"):
        market = np.nanmean(np.where(np.any(np.isfinite(crowd), axis=1, keepdims=True), crowd, 0), axis=1)
    market_wild = np.sqrt(_mean_of_last(market[:, None] ** 2, 63)) + 1e-5
    own = {f"return {k} days ago" if k else "return today": np.vstack([np.full((k, r.shape[1]), np.nan), r[:len(r) - k]]) / wild for k in range(5)}
    own |= {f"mean return, {n} days": _mean_of_last(r, n) * np.sqrt(n) / wild for n in (5, 21, 126)}
    own["recent against usual swings"] = np.log((np.sqrt(_mean_of_last(r * r, 5)) + 1e-4) / wild)
    own["return today against the market"] = (r - market[:, None]) / wild
    for n in (1, 5, 21):
        own[f"market, {n} days"] = np.repeat(_mean_of_last(market[:, None], n) * np.sqrt(n) / market_wild if n > 1 else market[:, None] / market_wild, r.shape[1], axis=1)
    if p.gap is not None:
        own["gap this morning"] = p.gap / wild
    if p.volume is not None:
        log = np.log(np.where(p.volume > 0, p.volume, np.nan))
        own["money traded against usual"] = log - _mean_of_last(log, 21)
    return np.clip(np.stack(list(own.values()), axis=2), -5, 5).astype(np.float32), list(own)


def tomorrow(p: Panel) -> np.ndarray:
    """Return of the next trading day, in the row of today."""
    return np.vstack([p.ret[1:], np.full((1, p.ret.shape[1]), np.nan, dtype=p.ret.dtype)])


def opening_to_opening(p: Panel) -> tuple[np.ndarray, int]:
    """Return from tomorrow's opening to the opening after, in the row of today. An opening more than 80% away from the close before
    or the close after is taken as an error, by the same rule as for closes. Also returns how many were dropped."""
    gap, ret = p.gap.astype(np.float64), p.ret.astype(np.float64)
    inside = (1 + ret) / (1 + gap) - 1                                  # opening to close of one day
    wrong = np.isfinite(gap) & ((np.abs(gap) > JUMP) | (np.abs(inside) > JUMP))
    gap, inside = np.where(wrong, np.nan, gap), np.where(wrong, np.nan, inside)
    return np.vstack([(1 + inside[1:-1]) * (1 + gap[2:]) - 1, np.full((2, gap.shape[1]), np.nan)]), int((wrong & p.member).sum())
