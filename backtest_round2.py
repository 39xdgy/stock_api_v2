"""
Round-2 strategy backtest.

Runs StrategyBacktestService in-process against daily prices downloaded once
and cached, so a full grid takes minutes, not hours. The service's own code
does the selection, trading and scoring, exactly as the
/strategy_backtest/simulate endpoint does; only the price source and the
pauses between requests are swapped out.

What it adds over round 1 (backtest_all_combinations.py,
backtest_macd_kdj.py):
- every quarter's result is saved, not just the average
- two benchmarks per quarter: SPY, and buying the same selected stocks
  at the first open and selling at the last close (0.1% commission each way)
- a KDJ threshold grid: buy 25/30/35 x sell 65/70/75
- RSI and confirmation modes; a failed quarter is recorded, not skipped
- a market filter: new entries only while SPY closed above its
  200-day average the day before the order
- the 2026 quarters, which did not exist when round 1 picked KDJ 30/70

Usage:
    python3 backtest_round2.py              # use the cache if present
    python3 backtest_round2.py --refresh    # re-download prices
    python3 backtest_round2.py --only kdj_30_70,macd   # writes *_partial.csv
"""

import argparse
import os
import pickle
import sys
import time as _time
import types
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)  # StockFetcher reads stocks_by_market_cap.json from the cwd
# Research needs every indicator, including the ones the API turns off by
# default. Set before any app import so worker processes inherit it.
os.environ.setdefault("ENABLE_EXPERIMENTAL_INDICATORS", "true")
sys.path.insert(0, ROOT)

CACHE = os.path.join(ROOT, ".backtest_cache", "daily_prices.pkl")
DATA_START = "2020-06-01"  # SPY's 200-day average needs ~10 months before 2022
DATA_END = "2026-10-01"
FIRST_SELECTION = date(2022, 1, 1)
LAST_TRADING_END = date(2026, 9, 30)
HOLDOUT_FROM = "2025-10"  # selection labels from here on trade in 2026

PERIODS_CSV = "backtest_round2_periods.csv"
SUMMARY_CSV = "backtest_round2_summary.csv"

# Same request as round 1, so the numbers are comparable.
BASE = dict(
    selection_combine_mode="union",
    selection_top_n=10,
    interval="1d",
    min_trades=3,
    stock_list=None,
    market_cap=["large_cap"],
    stop_loss_pct=5,
    take_profit_pct=None,
    exclude_rules=[{"field": "success_rate", "operator": ">=", "value": 95}],
    sort_rules=[
        {"field": "return_percentage", "order": "desc"},
        {"field": "success_rate", "order": "desc"},
    ],
)

# key, name, buy, sell, buy_threshold, sell_threshold, market_filter
STRATEGIES = [
    ("macd", "MACD", "macd", "macd", None, None, False),
    ("kdj_20_80", "KDJ 20/80", "kdj", "kdj", 20, 80, False),
    *[
        (f"kdj_{b}_{s}", f"KDJ {b}/{s}", "kdj", "kdj", b, s, False)
        for b in (25, 30, 35)
        for s in (65, 70, 75)
    ],
    ("kdj30_buy_macd_sell", "KDJ 30 buy + MACD sell", "kdj", "macd", 30, None, False),
    ("macd_buy_kdj80_sell", "MACD buy + KDJ 80 sell", "macd", "kdj", None, 80, False),
    ("rsi_30_70", "RSI 30/70", "rsi", "rsi", 30, 70, False),
    ("rsi_20_80", "RSI 20/80", "rsi", "rsi", 20, 80, False),
    ("macd_kdj_confirm", "MACD+KDJ confirm", "macd+kdj", "macd+kdj", 30, 70, False),
    ("macd_rsi_confirm", "MACD+RSI confirm", "macd+rsi", "macd+rsi", 30, 70, False),
    ("kdj_rsi_confirm", "KDJ+RSI confirm", "kdj+rsi", "kdj+rsi", 30, 70, False),
    ("triple_confirm", "MACD+KDJ+RSI confirm", "macd+kdj+rsi", "macd+kdj+rsi", 30, 70, False),
    ("kdj_30_70_spy200", "KDJ 30/70, SPY > 200-day", "kdj", "kdj", 30, 70, True),
    ("kdj30_buy_macd_sell_spy200", "KDJ 30 buy + MACD sell, SPY > 200-day", "kdj", "macd", 30, None, True),
]


def generate_periods():
    """Rolling quarters: select on one quarter, trade the next."""
    periods, d = [], FIRST_SELECTION
    while True:
        trading_end = d + relativedelta(months=6) - relativedelta(days=1)
        if trading_end > LAST_TRADING_END:
            return periods
        periods.append({
            "label": d.strftime("%Y-%m"),
            "selection_start": d.isoformat(),
            "selection_end": (d + relativedelta(months=3) - relativedelta(days=1)).isoformat(),
            "trading_start": (d + relativedelta(months=3)).isoformat(),
            "trading_end": trading_end.isoformat(),
        })
        d += relativedelta(months=3)


def trading_quarter(label):
    """'2022-01' selects in 2022 Q1 and trades in 2022 Q2."""
    y, m = map(int, label.split("-"))
    q = (m - 1) // 3 + 2
    return f"{y + (q > 4)}Q{q - 4 if q > 4 else q}"


# ---------------------------------------------------------------- prices

def load_prices(refresh):
    from app.services.stock_fetcher import StockFetcher
    import yfinance as yf

    symbols = sorted(set(StockFetcher().get_stocks_by_categories(["large_cap"])) | {"SPY"})
    if os.path.exists(CACHE) and not refresh:
        with open(CACHE, "rb") as f:
            prices = pickle.load(f)
        if set(symbols) <= set(prices):
            return prices
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    prices = {}
    for i in range(0, len(symbols), 50):
        chunk = symbols[i:i + 50]
        raw = yf.download(chunk, start=DATA_START, end=DATA_END, interval="1d",
                          auto_adjust=True, group_by="ticker", progress=False, threads=True)
        for s in chunk:
            try:
                df = raw[s][["Open", "High", "Low", "Close", "Volume"]].dropna(how="all")
            except KeyError:
                df = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
            df.index = pd.DatetimeIndex(df.index).tz_localize(None)
            prices[s] = df
        print(f"  downloaded {min(i + 50, len(symbols))}/{len(symbols)}", flush=True)
    with open(CACHE, "wb") as f:
        pickle.dump(prices, f)
    return prices


def window(df, start, end):
    """Rows in [start, end), the same slice yf.Ticker.history(start, end) returns."""
    idx = df.index
    return df.loc[(idx >= pd.Timestamp(start)) & (idx < pd.Timestamp(end))]


# ---------------------------------------------------------------- worker

PRICES = {}
SPY_ABOVE_200 = None
EMPTY = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])


class CachedTicker:
    def __init__(self, symbol):
        self.df = PRICES.get(symbol.upper(), EMPTY)

    def history(self, start=None, end=None, period=None, interval="1d", auto_adjust=True, **_):
        if start is None or end is None:
            raise ValueError("backtest_round2 only serves date ranges")
        return window(self.df, start, end).copy()


def init_worker(prices):
    global PRICES, SPY_ABOVE_200
    PRICES = prices
    spy = prices["SPY"]["Close"]
    SPY_ABOVE_200 = (spy > spy.rolling(200).mean()).rename("ok")

    import app.services.market_scanner as ms
    ms.yf = types.SimpleNamespace(Ticker=CachedTicker)
    ms.time = types.SimpleNamespace(sleep=lambda s: None, time=_time.time)


def set_market_filter(on):
    """Gate buy signals on SPY's close vs its 200-day average (sells untouched)."""
    from app.services.signal_detector import SignalDetector
    if not hasattr(SignalDetector, "_ungated"):
        SignalDetector._ungated = SignalDetector.generate_signals
    if not on:
        SignalDetector.generate_signals = SignalDetector._ungated
        return

    def gated(self, df, *a, **k):
        buys, sells = SignalDetector._ungated(self, df, *a, **k)
        ok = SPY_ABOVE_200.reindex(pd.DatetimeIndex(df.index).tz_localize(None).normalize())
        ok = ok.fillna(False).to_numpy()
        return [b if o else 0 for b, o in zip(buys, ok)], sells

    SignalDetector.generate_signals = gated


def buy_and_hold(symbols, start, end, commission):
    """Equal-weight return of buying at the first open and selling at the last close."""
    rets = []
    for s in symbols:
        w = window(PRICES.get(s, EMPTY), start, end)
        if len(w) < 2:
            continue
        rets.append(((1 - commission) ** 2 * w["Close"].iloc[-1] / w["Open"].iloc[0] - 1) * 100)
    return round(float(np.mean(rets)), 2) if rets else np.nan


def run_strategy(strat):
    from app.core.config import settings
    from app.services.strategy_backtest import StrategyBacktestService

    key, name, buy, sell, bt, st, market_filter = strat
    set_market_filter(market_filter)
    svc = StrategyBacktestService()
    rows = []
    for p in generate_periods():
        row = {"key": key, "strategy": name, "period": p["label"],
               "trading_quarter": trading_quarter(p["label"]),
               "trading_start": p["trading_start"], "trading_end": p["trading_end"]}
        t0 = _time.time()
        try:
            res = svc.run_backtest(
                selection_periods=[{"start_date": p["selection_start"], "end_date": p["selection_end"], "label": "3mo"}],
                trading_start_date=p["trading_start"], trading_end_date=p["trading_end"],
                buy_indicator=buy, sell_indicator=sell, buy_threshold=bt, sell_threshold=st,
                **BASE,
            )
        except Exception as e:  # recorded, never skipped
            res = {"error": f"{type(e).__name__}: {e}"}
        trading = res.get("trading_phase", {})
        err = res.get("error") or trading.get("error")
        if err and str(err).startswith("No stocks selected"):
            # Nothing made min_trades in the selection quarter: the strategy
            # would sit in cash, so count a 0% quarter rather than drop it.
            rows.append({**row, "selected": 0, "traded": 0, "strategy_return": 0.0,
                         "total_trades": 0, "same_stock_hold": np.nan, "stocks": "",
                         "cash": True, "error": ""})
            continue
        if err:
            rows.append({**row, "error": str(err)[:300]})
            continue
        agg = trading["aggregate_performance"]
        traded = [r["stock"] for r in trading["individual_results"]]
        rows.append({
            **row,
            "selected": res["selection_phase"]["selection_count"],
            "traded": len(traded),
            "selection_return": res["selection_phase"]["aggregate_selection_performance"]["avg_return_percentage"],
            "strategy_return": agg["avg_return_percentage"],
            "success_rate": agg["avg_success_rate"],
            "total_trades": agg["total_trades"],
            "same_stock_hold": buy_and_hold(traded, p["trading_start"], p["trading_end"], settings.commission_rate),
            "stocks": " ".join(sorted(traded)),
            "seconds": round(_time.time() - t0, 1),
            "cash": False,
            "error": "",
        })
    return rows


# ---------------------------------------------------------------- summary

def spy_returns(prices):
    out = {}
    for p in generate_periods():
        w = window(prices["SPY"], p["trading_start"], p["trading_end"])
        out[p["label"]] = round((w["Close"].iloc[-1] / w["Open"].iloc[0] - 1) * 100, 2)
    return out


def summarize(df):
    out = []
    for (key, name), g in df.groupby(["key", "strategy"], sort=False):
        ok = g[g["error"] == ""]
        row = {"key": key, "strategy": name, "failed_quarters": int((g["error"] != "").sum()),
               "cash_quarters": int(ok["cash"].astype(bool).sum())}
        for tag, part in (("2022_2025", ok[ok["period"] < HOLDOUT_FROM]), ("2026", ok[ok["period"] >= HOLDOUT_FROM])):
            n = len(part)
            if not n:
                continue
            r = part["strategy_return"]
            ex = r - part["spy"]
            exh = (r - part["same_stock_hold"]).dropna()
            row.update({
                f"{tag}_quarters": n,
                f"{tag}_avg": round(r.mean(), 2),
                f"{tag}_median": round(r.median(), 2),
                f"{tag}_positive": f"{int((r > 0).sum())}/{n}",
                f"{tag}_beat_spy": f"{int((ex > 0).sum())}/{n}",
                f"{tag}_avg_vs_spy": round(ex.mean(), 2),
                f"{tag}_t_vs_spy": round(ex.mean() / (ex.std(ddof=1) / np.sqrt(n)), 2) if n > 2 and ex.std() > 0 else np.nan,
                f"{tag}_avg_vs_spy_without_best": round((ex.sum() - ex.max()) / (n - 1), 2) if n > 1 else np.nan,
                f"{tag}_beat_same_stock_hold": f"{int((exh > 0).sum())}/{len(exh)}",
                f"{tag}_avg_vs_same_stock_hold": round(exh.mean(), 2) if len(exh) else np.nan,
                f"{tag}_worst": round(r.min(), 2),
                f"{tag}_avg_trades": round(part["total_trades"].mean(), 1),
            })
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download prices")
    ap.add_argument("--only", help="comma-separated strategy keys")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = ap.parse_args()

    strategies = STRATEGIES
    if args.only:
        keep = set(args.only.split(","))
        strategies = [s for s in STRATEGIES if s[0] in keep]

    print("Loading prices...", flush=True)
    prices = load_prices(args.refresh)
    print(f"{len(prices)} symbols, {len(generate_periods())} quarters, {len(strategies)} strategies", flush=True)

    t0 = _time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(prices,)) as pool:
        for strat, part in zip(strategies, pool.map(run_strategy, strategies)):
            bad = sum(1 for r in part if r["error"])
            print(f"  {strat[1]:<40} done{f', {bad} failed quarters' if bad else ''}", flush=True)
            rows.extend(part)
    print(f"Backtests took {(_time.time() - t0) / 60:.1f} min", flush=True)

    df = pd.DataFrame(rows)
    df["error"] = df["error"].fillna("")
    df["spy"] = df["period"].map(spy_returns(prices))
    # A partial run must not overwrite the full grid's results.
    periods_csv, summary_csv = PERIODS_CSV, SUMMARY_CSV
    if args.only:
        periods_csv = periods_csv.replace(".csv", "_partial.csv")
        summary_csv = summary_csv.replace(".csv", "_partial.csv")
    df.to_csv(periods_csv, index=False)
    summary = summarize(df)
    summary.to_csv(summary_csv, index=False)
    print(f"Saved {periods_csv} and {summary_csv}")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary[["strategy", "failed_quarters", "cash_quarters", "2022_2025_avg", "2022_2025_beat_spy",
                       "2022_2025_avg_vs_spy", "2022_2025_t_vs_spy", "2022_2025_avg_vs_same_stock_hold",
                       "2026_avg", "2026_avg_vs_spy"]].to_string(index=False))


if __name__ == "__main__":
    main()
