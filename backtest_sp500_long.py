"""
Long point-in-time backtest: the S&P 500 as it stood each quarter, from
selection in 2015 Q1 (trading 2015 Q2) to trading 2026 Q3, 46 quarters.

backtest_sp500_pit.py covers only 2022-2026 (18 quarters). This script
reuses its membership rebuild and strategy runner over a longer window that
includes the 2015-16 chop, 2018 Q4, the 2020 crash and the 2022 bear market.

It keeps its own price cache (.backtest_cache/sp500_long_prices.pkl).
yfinance has no prices for most delisted stocks, so the further back a
quarter is, the more of its index is missing; the coverage table says how
much.

Usage:
    python3 backtest_sp500_long.py            # cached prices
    python3 backtest_sp500_long.py --refresh  # re-download prices
"""

import argparse
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numpy as np
import pandas as pd

import backtest_round2 as bt
import backtest_sp500_pit as pit

# Module-level so spawned worker processes, which re-import this file, get
# the same window.
bt.FIRST_SELECTION = date(2015, 1, 1)
bt.DATA_START = "2014-01-01"  # SPY's 200-day average and indicator warm-up for 2015

PRICES_CACHE = os.path.join(bt.ROOT, ".backtest_cache", "sp500_long_prices.pkl")
OUT_PERIODS = "backtest_sp500_long_periods.csv"
OUT_SUMMARY = "backtest_sp500_long_summary.csv"
OUT_COVERAGE = "backtest_sp500_long_coverage.csv"
KEYS = ["kdj_30_70", "kdj_30_70_spy200", "kdj30_buy_macd_sell", "kdj_35_65",
        "kdj_30_65", "macd", "kdj_20_80", "rsi_30_70"]
ERAS = [("2015_2019", 2015, 2019), ("2020_2021", 2020, 2021), ("2022_2025", 2022, 2025),
        ("2026", 2026, 2026), ("all", 2015, 2026)]


def load_prices(symbols, refresh):
    import yfinance as yf

    prices = {}
    if os.path.exists(PRICES_CACHE) and not refresh:
        with open(PRICES_CACHE, "rb") as f:
            prices = pickle.load(f)
    missing = sorted(set(symbols) - set(prices))
    for i in range(0, len(missing), 50):
        chunk = missing[i:i + 50]
        raw = yf.download(chunk, start=bt.DATA_START, end=bt.DATA_END, interval="1d",
                          auto_adjust=True, group_by="ticker", progress=False, threads=True)
        for s in chunk:
            try:
                df = raw[s][["Open", "High", "Low", "Close", "Volume"]].dropna(how="all")
            except KeyError:
                df = bt.EMPTY.copy()
            df.index = pd.DatetimeIndex(df.index).tz_localize(None)
            prices[s] = df
        print(f"  downloaded {min(i + 50, len(missing))}/{len(missing)}", flush=True)
    if missing:
        os.makedirs(os.path.dirname(PRICES_CACHE), exist_ok=True)
        with open(PRICES_CACHE, "wb") as f:
            pickle.dump(prices, f)
    return prices


def t_stat(x):
    x = pd.Series(x).dropna()
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 and x.std() > 0 else np.nan


def compounded(r):
    return (np.prod(1 + pd.Series(r).fillna(0) / 100) - 1) * 100


def max_drawdown(r):
    curve = np.cumprod(1 + pd.Series(r).fillna(0).to_numpy() / 100)
    peak = np.maximum.accumulate(np.concatenate([[1.0], curve]))[1:]
    return ((curve / peak - 1).min()) * 100


def main():
    from app.core.config import settings

    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = ap.parse_args()

    current = {pit.yahoo(t) for t in pd.read_csv(pit.CONSTITUENTS_CSV)["ticker"]}
    changes = pd.read_csv(pit.CHANGES_CSV, parse_dates=["date"])
    periods = bt.generate_periods()
    print(f"{len(periods)} quarters: trading {bt.trading_quarter(periods[0]['label'])} "
          f"to {bt.trading_quarter(periods[-1]['label'])}", flush=True)
    members = {p["label"]: pit.members_on(p["selection_start"], current, changes) for p in periods}
    prices = load_prices(set().union(*members.values()) | {"SPY"}, args.refresh)

    universes, coverage = {}, []
    for p in periods:
        m = members[p["label"]]
        ok = sorted(s for s in m if pit.has_data(prices.get(s, bt.EMPTY), p["selection_start"], p["selection_end"]))
        universes[p["label"]] = ok
        coverage.append({"period": p["label"], "year": int(p["selection_start"][:4]), "members": len(m),
                         "with_prices": len(ok), "missing": " ".join(sorted(m - set(ok)))})
    cov = pd.DataFrame(coverage)
    cov.to_csv(OUT_COVERAGE, index=False)
    by_year = cov.groupby("year")[["members", "with_prices"]].mean()
    by_year["missing_pct"] = 100 * (1 - by_year.with_prices / by_year.members)
    print("Coverage by selection year (average per quarter):")
    print(by_year.round(1).to_string())

    strategies = [s for s in bt.STRATEGIES if s[0] in KEYS]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=pit.init,
                             initargs=(prices, universes)) as pool:
        for part in pool.map(pit.run, strategies):
            rows += part
            bad = sum(1 for r in part if r["error"])
            print(f"  {part[0]['strategy']:28s} done{f', {bad} failed' if bad else ''}", flush=True)
    df = pd.DataFrame(rows)

    rng = np.random.default_rng(0)
    c = settings.commission_rate
    bench = []
    for p in periods:
        u = universes[p["label"]]
        sel = {s: pit.quarter_return(prices[s], p["selection_start"], p["selection_end"], 0) for s in u}
        trd = {s: pit.quarter_return(prices[s], p["trading_start"], p["trading_end"], c) for s in u}
        r = np.array([v for v in trd.values() if np.isfinite(v)])
        momentum = sorted((s for s in u if np.isfinite(sel[s]) and np.isfinite(trd[s])),
                          key=sel.get, reverse=True)[:10]
        bench.append({
            "period": p["label"],
            "spy": pit.quarter_return(prices["SPY"], p["trading_start"], p["trading_end"], 0),
            "universe_hold": r.mean(),
            "random10_median": np.median([r[rng.choice(len(r), 10, replace=False)].mean()
                                          for _ in range(pit.RANDOM_DRAWS)]),
            "momentum10_hold": np.mean([trd[s] for s in momentum]),
        })
    df = df.merge(pd.DataFrame(bench), on="period").merge(cov[["period", "members", "with_prices"]], on="period")
    df["year"] = df["trading_quarter"].str[:4].astype(int)
    df.round(2).to_csv(OUT_PERIODS, index=False)

    summary = []
    for era, y0, y1 in ERAS:
        part = df[(df.year >= y0) & (df.year <= y1)]
        for key, g in part.groupby("key", sort=False):
            g = g[g.error == ""].sort_values("period")
            r, spy = g.strategy_return, g.spy
            vs = r - spy
            hold_vs_u = g.same_stock_hold - g.universe_hold
            summary.append({
                "era": era, "key": key, "strategy": g.strategy.iloc[0], "quarters": len(g),
                "avg": r.mean(), "median": r.median(), "spy_avg": spy.mean(),
                "avg_vs_spy": vs.mean(), "t_vs_spy": t_stat(vs), "beat_spy": f"{int((vs > 0).sum())}/{len(g)}",
                "worst": r.min(), "spy_worst": spy.min(),
                "compounded": compounded(r), "spy_compounded": compounded(spy),
                "universe_compounded": compounded(g.universe_hold),
                "max_drawdown": max_drawdown(r), "spy_max_drawdown": max_drawdown(spy),
                "hold_selected": g.same_stock_hold.mean(), "universe_hold": g.universe_hold.mean(),
                "random10": g.random10_median.mean(), "momentum10": g.momentum10_hold.mean(),
                "hold_vs_universe": hold_vs_u.mean(), "t_hold_vs_universe": t_stat(hold_vs_u),
                "hold_selected_compounded": compounded(g.same_stock_hold),
            })
    s = pd.DataFrame(summary).round(2)
    s.to_csv(OUT_SUMMARY, index=False)
    pd.set_option("display.width", 250)
    print(s[["era", "strategy", "quarters", "avg", "avg_vs_spy", "t_vs_spy", "beat_spy", "worst",
             "compounded", "spy_compounded", "max_drawdown", "spy_max_drawdown",
             "hold_vs_universe", "t_hold_vs_universe"]].to_string(index=False))
    print(f"\nSaved {OUT_PERIODS}, {OUT_SUMMARY} and {OUT_COVERAGE}")


if __name__ == "__main__":
    main()
