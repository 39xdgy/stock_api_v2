"""
Point-in-time check of backtest_round2's results.

backtest_round2 draws its stocks from stocks_by_market_cap.json, a list of
large caps as of 2025-07. Every stock in it survived to become large, so
"select 10, then hold them" looks better than it would have in real time.
This script reruns the same strategies on the S&P 500 as it stood at the
start of each selection quarter, rebuilt from Wikipedia's list of current
components and its log of additions and removals.

What it still cannot fix: yfinance has no prices for most delisted stocks,
so stocks later taken over or bankrupted drop out of a quarter's universe.
The script reports how much of each quarter's index that removes.

Per quarter it records each strategy's return, holding the same selected
stocks, SPY, an equal-weight hold of the whole point-in-time universe, the
median of 10 random stocks from it, and the previous quarter's 10 best
performers.

Usage:
    python3 backtest_sp500_pit.py             # cached membership and prices
    python3 backtest_sp500_pit.py --refresh   # re-fetch both
"""

import argparse
import io
import os
import pickle
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import backtest_round2 as bt

CONSTITUENTS_CSV = "sp500_constituents.csv"
CHANGES_CSV = "sp500_changes.csv"
PRICES_CACHE = os.path.join(bt.ROOT, ".backtest_cache", "sp500_prices.pkl")
OUT_PERIODS = "backtest_sp500_pit_periods.csv"
OUT_SUMMARY = "backtest_sp500_pit_summary.csv"
UA = {"User-Agent": "Mozilla/5.0 (backtest research script)"}
RANDOM_DRAWS = 5000
KEYS = ["kdj_30_70", "kdj_30_70_spy200", "kdj30_buy_macd_sell", "kdj_35_65", "kdj_30_65", "macd", "rsi_30_70"]


# ---------------------------------------------------------------- membership

def yahoo(t):
    return str(t).strip().replace(".", "-")


def fetch_tables():
    def get(url):
        return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30).read().decode()

    current = pd.read_html(io.StringIO(get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")))[0]
    changes = pd.read_html(io.StringIO(get("https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500")))[0]
    changes.columns = ["date", "added", "added_name", "removed", "removed_name", "reason", "refs"]
    changes["date"] = pd.to_datetime(changes["date"], format="mixed")
    current[["Symbol", "Security"]].rename(columns={"Symbol": "ticker", "Security": "name"}).to_csv(CONSTITUENTS_CSV, index=False)
    changes.drop(columns="refs").to_csv(CHANGES_CSV, index=False)


def members_on(day, current, changes):
    """The index's members on `day`: today's list with later changes undone."""
    m = set(current)
    for _, c in changes[changes["date"] > pd.Timestamp(day)].sort_values("date", ascending=False).iterrows():
        if isinstance(c["added"], str):
            m.discard(yahoo(c["added"]))
        if isinstance(c["removed"], str):
            m.add(yahoo(c["removed"]))
    return m


# ---------------------------------------------------------------- prices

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


def has_data(df, start, end):
    return len(bt.window(df, start, end)) >= 20


# ---------------------------------------------------------------- strategies

UNIVERSES = {}


def init(prices, universes):
    bt.init_worker(prices)
    UNIVERSES.update(universes)


def run(strat):
    from app.core.config import settings
    from app.services.strategy_backtest import StrategyBacktestService

    key, name, buy, sell, b_th, s_th, market_filter = strat
    bt.set_market_filter(market_filter)
    svc = StrategyBacktestService()
    base = {**bt.BASE, "market_cap": None}
    rows = []
    for p in bt.generate_periods():
        row = {"key": key, "strategy": name, "period": p["label"], "trading_quarter": bt.trading_quarter(p["label"])}
        base["stock_list"] = UNIVERSES[p["label"]]
        try:
            res = svc.run_backtest(
                selection_periods=[{"start_date": p["selection_start"], "end_date": p["selection_end"], "label": "3mo"}],
                trading_start_date=p["trading_start"], trading_end_date=p["trading_end"],
                buy_indicator=buy, sell_indicator=sell, buy_threshold=b_th, sell_threshold=s_th, **base,
            )
        except Exception as e:
            res = {"error": f"{type(e).__name__}: {e}"}
        trading = res.get("trading_phase", {})
        err = res.get("error") or trading.get("error")
        if err and str(err).startswith("No stocks selected"):
            # Nothing qualified: the strategy sits in cash for the quarter.
            rows.append({**row, "strategy_return": 0.0, "same_stock_hold": np.nan, "stocks": "", "error": ""})
            continue
        if err:
            rows.append({**row, "strategy_return": np.nan, "same_stock_hold": np.nan, "stocks": "", "error": str(err)[:300]})
            continue
        traded = [r["stock"] for r in trading["individual_results"]]
        rows.append({
            **row,
            "strategy_return": trading["aggregate_performance"]["avg_return_percentage"],
            "same_stock_hold": bt.buy_and_hold(traded, p["trading_start"], p["trading_end"], settings.commission_rate),
            "stocks": " ".join(sorted(traded)),
            "error": "",
        })
    return rows


# ---------------------------------------------------------------- main

def quarter_return(df, start, end, commission):
    w = bt.window(df, start, end)
    if len(w) < 2:
        return np.nan
    return ((1 - commission) ** 2 * w["Close"].iloc[-1] / w["Open"].iloc[0] - 1) * 100


def main():
    from app.core.config import settings

    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    if args.refresh or not (os.path.exists(CONSTITUENTS_CSV) and os.path.exists(CHANGES_CSV)):
        fetch_tables()
    current = {yahoo(t) for t in pd.read_csv(CONSTITUENTS_CSV)["ticker"]}
    changes = pd.read_csv(CHANGES_CSV, parse_dates=["date"])

    periods = bt.generate_periods()
    members = {p["label"]: members_on(p["selection_start"], current, changes) for p in periods}
    prices = load_prices(set().union(*members.values()) | {"SPY"}, args.refresh)

    universes, coverage = {}, []
    for p in periods:
        m = members[p["label"]]
        ok = sorted(s for s in m if has_data(prices.get(s, bt.EMPTY), p["selection_start"], p["selection_end"]))
        universes[p["label"]] = ok
        coverage.append({"period": p["label"], "members": len(m), "with_prices": len(ok),
                         "missing": " ".join(sorted(m - set(ok)))})
    cov = pd.DataFrame(coverage)
    print(f"Index members per quarter: {cov.members.min()}-{cov.members.max()}; "
          f"with prices: {cov.with_prices.min()}-{cov.with_prices.max()} "
          f"(missing {100 * (1 - cov.with_prices.sum() / cov.members.sum()):.1f}%)")

    strategies = [s for s in bt.STRATEGIES if s[0] in KEYS]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init, initargs=(prices, universes)) as pool:
        for part in pool.map(run, strategies):
            rows += part
            print(f"  {part[0]['strategy']:28s} done", flush=True)
    df = pd.DataFrame(rows)

    rng = np.random.default_rng(0)
    c = settings.commission_rate
    bench = []
    for p in periods:
        u = universes[p["label"]]
        sel = {s: quarter_return(prices[s], p["selection_start"], p["selection_end"], 0) for s in u}
        trd = {s: quarter_return(prices[s], p["trading_start"], p["trading_end"], c) for s in u}
        # A stock that stopped trading mid-quarter counts at its last close.
        r = np.array([v for v in trd.values() if np.isfinite(v)])
        momentum = sorted((s for s in u if np.isfinite(sel[s]) and np.isfinite(trd[s])), key=sel.get, reverse=True)[:10]
        bench.append({
            "period": p["label"],
            "spy": quarter_return(prices["SPY"], p["trading_start"], p["trading_end"], 0),
            "universe_hold": r.mean(),
            "random10_median": np.median([r[rng.choice(len(r), 10, replace=False)].mean() for _ in range(RANDOM_DRAWS)]),
            "momentum10_hold": np.mean([trd[s] for s in momentum]),
        })
    df = df.merge(pd.DataFrame(bench), on="period").merge(cov[["period", "members", "with_prices"]], on="period")
    df.round(2).to_csv(OUT_PERIODS, index=False)

    summary = []
    for tag, part in (("2022_2025", df[df.period < bt.HOLDOUT_FROM]), ("2026", df[df.period >= bt.HOLDOUT_FROM])):
        for key, g in part.groupby("key", sort=False):
            g = g[g.error == ""]
            vs_spy = g.strategy_return - g.spy
            hold_vs_u = (g.same_stock_hold - g.universe_hold).dropna()
            t = lambda x: x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 and x.std() > 0 else np.nan
            summary.append({
                "period": tag, "strategy": g.strategy.iloc[0], "quarters": len(g),
                "avg": g.strategy_return.mean(), "spy": g.spy.mean(),
                "avg_vs_spy": vs_spy.mean(), "t_vs_spy": t(vs_spy), "beat_spy": f"{int((vs_spy > 0).sum())}/{len(g)}",
                "worst": g.strategy_return.min(),
                "hold_selected": g.same_stock_hold.mean(), "universe_hold": g.universe_hold.mean(),
                "random10": g.random10_median.mean(), "momentum10": g.momentum10_hold.mean(),
                "hold_vs_universe": hold_vs_u.mean(), "t_hold_vs_universe": t(hold_vs_u),
            })
    s = pd.DataFrame(summary).round(2)
    s.to_csv(OUT_SUMMARY, index=False)
    pd.set_option("display.width", 250)
    print(s.to_string(index=False))
    print(f"\nSaved {OUT_PERIODS} and {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
