"""
Forward paper-trading record for the selections the backtests left standing.

Each quarter, for each tracked selection strategy (default KDJ 30/70 and
KDJ 35/65, from backtest_round2.STRATEGIES):
  1. Select: run the strategy backtest (same request as backtest_round2.py:
     top 10, min 3 trades, 5% stop loss) over the S&P 500 on the quarter
     that just ended.
  2. Hold: "buy" the picks equal-weight at the latest close and hold them
     to the end of the quarter.
  3. Compare with SPY over the same days, and with trading the same picks
     by the strategy's own rules over the quarter.
Plus a naive baseline, top10_volatility: the 10 stocks in the same universe
with the most volatile daily returns over the selection quarter. If a
strategy's picks can't beat that, the selection adds nothing beyond beta.

No broker and no real money: prices go into two CSV files.

  paper_portfolio.csv          one row per position: quarter, strategy,
                               opened_on, price_date, symbol, role
                               (pick/spy), open_price, backfilled
  paper_portfolio_summary.csv  one row per closed quarter and strategy

Commands (all take --as-of YYYY-MM-DD to pretend today is another day, and
--strategies kdj_30_70,kdj_35_65 to choose what to track):

  python3 paper_portfolio.py open      # open the quarter containing today
  python3 paper_portfolio.py close     # close every open quarter that has ended
  python3 paper_portfolio.py status    # open positions and the record so far
  python3 paper_portfolio.py backfill --from 2026Q1

`open` skips strategies already open for the quarter, and refuses a
quarter more than OPEN_GRACE_DAYS old unless --allow-late: picks recorded
late would see part of the quarter they are meant to predict. The schedule
in deploy/com.stocks.paper-portfolio.plist runs `close` then `open` on the
2nd of each quarter's first month.

`backfill` replays past quarters as if the schedule had run on time (the
2nd of the quarter), using the S&P 500 as it stood then, and marks the rows
backfilled. A quarter still in progress is opened and left open.

Returns are computed at close from split- and dividend-adjusted prices
fetched then, from the close on price_date to the last close of the
quarter. open_price is the unadjusted close seen on the day, kept for the
record. Picks pay 0.1% commission each way; SPY pays none.
"""

import argparse
import os
import pickle
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import backtest_round2 as bt  # noqa: E402  (strategy definitions and the base request)

POSITIONS_CSV = os.path.join(ROOT, "paper_portfolio.csv")
SUMMARY_CSV = os.path.join(ROOT, "paper_portfolio_summary.csv")
CONSTITUENTS_CSV = os.path.join(ROOT, "sp500_constituents.csv")
CHANGES_CSV = os.path.join(ROOT, "sp500_changes.csv")
# backfill's own price cache, seeded read-only from backtest_sp500_pit.py's.
PRICE_CACHE = os.path.join(ROOT, ".backtest_cache", "paper_prices.pkl")
SEED_CACHE = os.path.join(ROOT, ".backtest_cache", "sp500_prices.pkl")

DEFAULT_STRATEGIES = ["kdj_30_70", "kdj_35_65"]
BASELINE = "top10_volatility"
SPY = "SPY"
SELECTION = {**bt.BASE, "stock_list": None, "market_cap": None}
COMMISSION = 0.001
OPEN_GRACE_DAYS = 10
MIN_VOL_BARS = 40

POSITION_COLS = ["quarter", "strategy", "opened_on", "price_date", "symbol", "role", "open_price", "backfilled"]
SUMMARY_COLS = ["quarter", "strategy", "opened_on", "price_date", "closed_on", "last_price_date", "n_picks",
                "picks_return", "spy_return", "strategy_return", "picks_vs_spy", "strategy_vs_spy",
                "pick_returns", "backfilled"]


def strategy_spec(key: str) -> dict:
    for k, name, buy, sell, b_th, s_th, market_filter in bt.STRATEGIES:
        if k == key:
            if market_filter:
                raise ValueError(f"{key}: strategies with the SPY 200-day filter aren't supported here")
            return dict(name=name, buy_indicator=buy, sell_indicator=sell,
                        buy_threshold=b_th, sell_threshold=s_th)
    raise ValueError(f"Unknown strategy '{key}'. Choose from {[s[0] for s in bt.STRATEGIES]}")


# ---------------------------------------------------------------- quarters

def quarter_of(d: date) -> str:
    return f"{d.year}Q{(d.month - 1) // 3 + 1}"


def quarter_bounds(q: str) -> Tuple[date, date]:
    """First and last calendar day of a quarter like '2026Q1'."""
    year, n = int(q[:4]), int(q[5])
    start = date(year, 3 * (n - 1) + 1, 1)
    nxt = date(year + (n == 4), 1 if n == 4 else 3 * n + 1, 1)
    return start, nxt - timedelta(days=1)


def previous_quarter(q: str) -> str:
    return quarter_of(quarter_bounds(q)[0] - timedelta(days=1))


def next_quarter(q: str) -> str:
    return quarter_of(quarter_bounds(q)[1] + timedelta(days=1))


# ---------------------------------------------------------------- prices

def history(symbol: str, start: date, end: date, adjusted: bool = True) -> pd.DataFrame:
    """Daily bars in [start, end], tz-naive index."""
    df = yf.Ticker(symbol).history(start=str(start), end=str(end + timedelta(days=1)),
                                   interval="1d", auto_adjust=adjusted)
    if df is None or df.empty:
        return pd.DataFrame(columns=["Close"])
    df = df.copy()
    df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
    return df[df.index <= pd.Timestamp(end)]


def last_close(symbol: str, on_or_before: date, adjusted: bool = False) -> Optional[Tuple[date, float]]:
    df = history(symbol, on_or_before - timedelta(days=10), on_or_before, adjusted)
    if df.empty:
        return None
    return df.index[-1].date(), float(df["Close"].iloc[-1])


def held_return(symbol: str, price_date: date, end: date, commission: float) -> Tuple[float, Optional[date]]:
    """Adjusted return (%) from the close on price_date to the last close on or before end."""
    df = history(symbol, price_date, end)
    if df.empty or pd.Timestamp(price_date) not in df.index:
        return np.nan, None
    p0 = float(df.loc[pd.Timestamp(price_date), "Close"])
    p1 = float(df["Close"].iloc[-1])
    return ((1 - commission) ** 2 * p1 / p0 - 1) * 100, df.index[-1].date()


def download(symbols: List[str], start: date, end: date, chunk: int = 50,
             retries: int = 5) -> Dict[str, pd.DataFrame]:
    """Adjusted daily bars in [start, end) for many symbols, a chunk per request.

    Yahoo rate-limits bursts; an empty chunk is retried after a growing pause.
    """
    out = {}
    symbols = sorted(set(symbols))
    for i in range(0, len(symbols), chunk):
        part = symbols[i:i + chunk]
        for attempt in range(retries):
            raw = yf.download(part, start=str(start), end=str(end), interval="1d", auto_adjust=True,
                              group_by="ticker", progress=False, threads=False)
            if raw is not None and not raw.empty:
                break
            wait = 60 * 2 ** attempt
            print(f"  download of {part[0]}..{part[-1]} came back empty (rate limit?); retrying in {wait}s",
                  flush=True)
            time.sleep(wait)
        else:
            print(f"  giving up on {part[0]}..{part[-1]}", flush=True)
            continue
        for sym in part:
            try:
                df = raw[sym] if len(part) > 1 else raw
                df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(how="all")
            except KeyError:
                continue
            df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
            if not df.empty:
                out[sym] = df
        time.sleep(2)
    return out


class CachedTicker:
    """Stands in for yf.Ticker, serving bars from an in-memory dict."""
    prices: Dict[str, pd.DataFrame] = {}

    def __init__(self, symbol):
        self.df = self.prices.get(symbol.upper())

    def history(self, start=None, end=None, **_):
        if self.df is None or start is None or end is None:
            return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
        idx = self.df.index
        return self.df[(idx >= pd.Timestamp(start)) & (idx < pd.Timestamp(end))]


def load_price_cache(symbols: List[str], start: date, end: date) -> Dict[str, pd.DataFrame]:
    """Bars for symbols over [start, end), from PRICE_CACHE, then SEED_CACHE, then Yahoo."""
    prices = {}
    if os.path.exists(PRICE_CACHE):
        with open(PRICE_CACHE, "rb") as f:
            prices = pickle.load(f)
    if os.path.exists(SEED_CACHE):
        with open(SEED_CACHE, "rb") as f:
            seed = pickle.load(f)
        for s in symbols:
            if s not in prices and s in seed and not seed[s].empty:
                prices[s] = seed[s]
    # Top up symbols whose data starts too late or stops before `end`.
    last_needed = pd.Timestamp(end) - pd.Timedelta(days=5)
    stale = [s for s in symbols if s not in prices or prices[s].empty or prices[s].index[-1] < last_needed]
    early = [s for s in symbols if s in prices and not prices[s].empty and prices[s].index[0] > pd.Timestamp(start) + pd.Timedelta(days=5)]
    if stale:
        tail_from = min((prices[s].index[-1].date() for s in stale if s in prices and not prices[s].empty),
                        default=start)
        missing = [s for s in stale if s not in prices]
        print(f"Topping up {len(stale)} symbols from {tail_from} ({len(missing)} not cached at all)...", flush=True)
        fresh = download(missing, start, end) if missing else {}
        fresh_tail = download([s for s in stale if s not in missing], tail_from - timedelta(days=5), end)
        for s, df in list(fresh.items()) + list(fresh_tail.items()):
            old = prices.get(s)
            if old is None or old.empty:
                prices[s] = df
            else:
                # Adjusted prices can shift with new dividends; rescale the new
                # tail to the cached history on the overlapping day.
                common = old.index.intersection(df.index)
                if len(common):
                    k = float(old.loc[common[-1], "Close"]) / float(df.loc[common[-1], "Close"])
                    df = df.copy()
                    df[["Open", "High", "Low", "Close"]] *= k
                prices[s] = pd.concat([old, df[df.index > old.index[-1]]])
    os.makedirs(os.path.dirname(PRICE_CACHE), exist_ok=True)
    with open(PRICE_CACHE, "wb") as f:
        pickle.dump(prices, f)
    if early:
        print(f"  note: {len(early)} symbols have no history back to {start} (listed later)")
    return prices


def use_cached_prices(prices: Dict[str, pd.DataFrame]) -> None:
    """Point this module and the market scanner at cached bars instead of Yahoo."""
    import app.services.market_scanner as ms
    CachedTicker.prices = prices
    fake = types.SimpleNamespace(Ticker=CachedTicker)
    global yf
    yf = fake
    ms.yf = fake
    ms.time = types.SimpleNamespace(sleep=lambda s: None, time=time.time)


# ---------------------------------------------------------------- universe

def _yahoo(t: str) -> str:
    return str(t).strip().replace(".", "-")


def current_universe(refresh: bool = False) -> List[str]:
    if refresh or not os.path.exists(CONSTITUENTS_CSV):
        import backtest_sp500_pit
        backtest_sp500_pit.fetch_tables()
    return sorted({_yahoo(t) for t in pd.read_csv(CONSTITUENTS_CSV)["ticker"]})


def universe_on(day: date) -> List[str]:
    """S&P 500 members on `day`, rebuilt from today's list and the change log."""
    import backtest_sp500_pit as pit
    current = {_yahoo(t) for t in pd.read_csv(CONSTITUENTS_CSV)["ticker"]}
    changes = pd.read_csv(CHANGES_CSV, parse_dates=["date"])
    return sorted(pit.members_on(day, current, changes))


# ---------------------------------------------------------------- selection

def _service():
    from app.services.strategy_backtest import StrategyBacktestService
    return StrategyBacktestService()


def select(key: str, quarter: str, universe: List[str]) -> List[str]:
    """Run strategy `key` over the quarter before `quarter`; return its picks."""
    spec = strategy_spec(key)
    sel_start, _ = quarter_bounds(previous_quarter(quarter))
    hold_start, _ = quarter_bounds(quarter)
    res = _service()._run_selection_phase(
        selection_periods=[{"start_date": sel_start, "end_date": hold_start, "label": previous_quarter(quarter)}],
        buy_indicator=spec["buy_indicator"], sell_indicator=spec["sell_indicator"],
        buy_threshold=spec["buy_threshold"], sell_threshold=spec["sell_threshold"],
        **{**SELECTION, "stock_list": universe},
    )
    if "error" in res:
        raise RuntimeError(res["error"])
    return sorted(res["selected_stocks"])


def select_volatile(quarter: str, universe: List[str], n: int = 10) -> List[str]:
    """The n stocks with the highest daily-return volatility over the previous quarter."""
    sel_start, sel_end = quarter_bounds(previous_quarter(quarter))
    closes = {}
    if hasattr(yf, "download"):  # real Yahoo: a few batch requests
        for sym, df in download(universe, sel_start, sel_end + timedelta(days=1)).items():
            closes[sym] = df["Close"]
    else:  # cached or fake prices
        with ThreadPoolExecutor(max_workers=8) as pool:
            for sym, df in zip(universe, pool.map(lambda s: history(s, sel_start, sel_end), universe)):
                closes[sym] = df["Close"]
    vols = {}
    for sym in universe:
        r = np.log(closes.get(sym, pd.Series(dtype=float)).astype(float)).diff().dropna()
        vols[sym] = float(r.std()) if len(r) >= MIN_VOL_BARS else np.nan
    ranked = sorted((s for s in vols if np.isfinite(vols[s])), key=vols.get, reverse=True)
    return sorted(ranked[:n])


def strategy_return(key: str, picks: List[str], quarter: str) -> float:
    """Average return of trading the picks by strategy `key`'s rules over the quarter."""
    if not picks:
        return 0.0
    spec = strategy_spec(key)
    start, end = quarter_bounds(quarter)
    res = _service()._run_trading_phase(
        stocks=picks, start_date=start, end_date=end + timedelta(days=1), interval="1d",
        buy_indicator=spec["buy_indicator"], sell_indicator=spec["sell_indicator"],
        buy_threshold=spec["buy_threshold"], sell_threshold=spec["sell_threshold"],
        stop_loss_pct=SELECTION["stop_loss_pct"], take_profit_pct=SELECTION["take_profit_pct"],
    )
    if res.get("error"):
        raise RuntimeError(res["error"])
    return float(res["aggregate_performance"].get("avg_return_percentage", np.nan))


# ---------------------------------------------------------------- book

def read_csv(path: str, cols: List[str]) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(columns=cols)
    return pd.read_csv(path, dtype={"quarter": str, "strategy": str})


def append_csv(path: str, rows: List[dict], cols: List[str]) -> None:
    if rows:
        pd.DataFrame(rows, columns=cols).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def open_quarter(as_of: date, strategies: Optional[List[str]] = None, universe: Optional[List[str]] = None,
                 allow_late: bool = False, backfilled: bool = False,
                 refresh_universe: bool = False) -> List[str]:
    """Record picks for the quarter containing as_of. Returns the strategies opened."""
    strategies = list(strategies or DEFAULT_STRATEGIES)
    for k in strategies:
        strategy_spec(k)
    q = quarter_of(as_of)
    q_start, _ = quarter_bounds(q)
    book = read_csv(POSITIONS_CSV, POSITION_COLS)
    already = set(book.loc[book["quarter"].astype(str) == q, "strategy"].astype(str))
    todo = [k for k in strategies + [BASELINE, SPY] if k not in already]
    if not todo:
        print(f"{q} is already open for {', '.join(sorted(already))}; nothing to do.")
        return []
    late = (as_of - q_start).days
    if late > OPEN_GRACE_DAYS and not allow_late:
        nq = next_quarter(q)
        print(f"{q} started {late} days ago; picks recorded now would have seen part of the quarter. "
              f"Next quarter to open: {nq} (on or after {quarter_bounds(nq)[0]}). Use --allow-late to open anyway.")
        return []

    if universe is None:
        universe = current_universe(refresh_universe)
    rows, opened = [], []

    def record(strategy, symbols, role):
        for sym in symbols:
            seen = last_close(sym, as_of)
            if seen is None:
                print(f"  {strategy}: no price for {sym}; skipped")
                continue
            rows.append({"quarter": q, "strategy": strategy, "opened_on": as_of.isoformat(),
                         "price_date": seen[0].isoformat(), "symbol": sym, "role": role,
                         "open_price": round(seen[1], 4), "backfilled": backfilled})

    for k in todo:
        if k == SPY:
            record(SPY, [SPY], "spy")
            append_csv(POSITIONS_CSV, rows, POSITION_COLS)
            rows.clear()
            continue
        print(f"Selecting {q} picks for {k} from {len(universe)} stocks on {previous_quarter(q)}...", flush=True)
        picks = select_volatile(q, universe) if k == BASELINE else select(k, q, universe)
        if picks:
            record(k, picks, "pick")
        else:  # sat in cash: keep a marker row so the quarter counts
            rows.append({"quarter": q, "strategy": k, "opened_on": as_of.isoformat(), "price_date": "",
                         "symbol": "", "role": "cash", "open_price": np.nan, "backfilled": backfilled})
        print(f"  {k}: {' '.join(picks) or '(no picks: cash)'}", flush=True)
        append_csv(POSITIONS_CSV, rows, POSITION_COLS)  # save as we go
        rows.clear()
        opened.append(k)
    return opened


def close_quarters(as_of: date) -> List[Tuple[str, str]]:
    """Close every (quarter, strategy) whose quarter ended before as_of."""
    book = read_csv(POSITIONS_CSV, POSITION_COLS)
    summary = read_csv(SUMMARY_CSV, SUMMARY_COLS)
    done = set(zip(summary["quarter"].astype(str), summary["strategy"].astype(str)))
    closed, rows = [], []
    for q, qpos in book.groupby("quarter", sort=True):
        q = str(q)
        _, q_end = quarter_bounds(q)
        if q_end >= as_of:
            continue
        spy = qpos[qpos.role == "spy"]
        if spy.empty:
            continue
        spy = spy.iloc[0]
        spy_r, spy_last = held_return(SPY, date.fromisoformat(str(spy["price_date"])), q_end, 0.0)
        for k, pos in qpos[qpos.role != "spy"].groupby("strategy", sort=False):
            if (q, k) in done:
                continue
            picks = pos[pos.role == "pick"]
            pick_returns = {}
            for _, p in picks.iterrows():
                pick_returns[p["symbol"]], _ = held_return(
                    p["symbol"], date.fromisoformat(str(p["price_date"])), q_end, COMMISSION)
            vals = [v for v in pick_returns.values() if np.isfinite(v)]
            picks_r = float(np.mean(vals)) if vals else 0.0  # no picks: cash
            strat_r = np.nan if k == BASELINE else strategy_return(k, sorted(pick_returns), q)
            rows.append({
                "quarter": q, "strategy": k, "opened_on": pos["opened_on"].iloc[0],
                "price_date": spy["price_date"], "closed_on": as_of.isoformat(),
                "last_price_date": (spy_last or q_end).isoformat(), "n_picks": len(picks),
                "picks_return": round(picks_r, 2), "spy_return": round(spy_r, 2),
                "strategy_return": round(strat_r, 2), "picks_vs_spy": round(picks_r - spy_r, 2),
                "strategy_vs_spy": round(strat_r - spy_r, 2),
                "pick_returns": " ".join(f"{s}:{v:+.1f}" for s, v in sorted(pick_returns.items())),
                "backfilled": bool(pos["backfilled"].astype(str).str.lower().eq("true").all()),
            })
            print(f"Closed {q} {k}: picks {picks_r:+.2f}%, SPY {spy_r:+.2f}%"
                  + ("" if k == BASELINE else f", strategy {strat_r:+.2f}%"))
            closed.append((q, k))
    append_csv(SUMMARY_CSV, rows, SUMMARY_COLS)
    if not closed:
        print("No quarter to close.")
    return closed


def status(as_of: date) -> None:
    book = read_csv(POSITIONS_CSV, POSITION_COLS)
    summary = read_csv(SUMMARY_CSV, SUMMARY_COLS)
    closed_qs = set(summary["quarter"].astype(str))
    for q in sorted(set(book["quarter"].astype(str)) - closed_qs):
        qpos = book[book.quarter.astype(str) == q]
        spy = qpos[qpos.role == "spy"]
        spy_r = held_return(SPY, date.fromisoformat(str(spy.price_date.iloc[0])), as_of, 0.0)[0] if len(spy) else np.nan
        print(f"\nOpen: {q} (opened {qpos.opened_on.iloc[0]}), marked to {as_of}; SPY {spy_r:+.2f}%")
        for k, pos in qpos[qpos.role == "pick"].groupby("strategy", sort=False):
            rets = {p.symbol: held_return(p.symbol, date.fromisoformat(str(p.price_date)), as_of, COMMISSION)[0]
                    for p in pos.itertuples()}
            avg = np.nanmean(list(rets.values()))
            print(f"  {k:18s} {avg:+7.2f}%  " + " ".join(f"{s} {v:+.1f}" for s, v in sorted(rets.items())))

    if summary.empty:
        print("\nNo closed quarters yet.")
        return
    print("\nClosed quarters:")
    print(summary[["quarter", "strategy", "picks_return", "spy_return", "strategy_return",
                   "picks_vs_spy", "backfilled"]].to_string(index=False))
    print("\nCompounded:")
    for k, g in summary.groupby("strategy", sort=False):
        growth = lambda s: (np.prod(1 + g[s].astype(float) / 100) - 1) * 100
        strat = "" if k == BASELINE else f", strategy {growth('strategy_return'):+.2f}%"
        print(f"  {k:18s} hold picks {growth('picks_return'):+.2f}% vs SPY {growth('spy_return'):+.2f}%{strat}; "
              f"picks beat SPY in {int((g.picks_vs_spy > 0).sum())}/{len(g)} quarters")


def backfill(from_quarter: str, as_of: date, strategies: Optional[List[str]] = None,
             cached: bool = True) -> None:
    """Replay quarters from from_quarter as if the schedule had run on the 2nd of each.

    With cached=True, prices come from a local cache filled by a few batch
    downloads, not ~1,500 single requests that Yahoo would rate-limit.
    Backfilled open_price values are then adjusted closes.
    """
    if cached:
        symbols, q = {SPY}, from_quarter
        while quarter_bounds(q)[0] <= as_of:
            symbols |= set(universe_on(quarter_bounds(previous_quarter(q))[0]))
            q = next_quarter(q)
        first = quarter_bounds(previous_quarter(from_quarter))[0] - timedelta(days=150)  # indicator warm-up
        use_cached_prices(load_price_cache(sorted(symbols), first, as_of + timedelta(days=1)))
    q = from_quarter
    while quarter_bounds(q)[0] <= as_of:
        start, _ = quarter_bounds(q)
        run_day = min(start + timedelta(days=1), as_of)
        close_quarters(run_day)
        open_quarter(run_day, strategies, universe=universe_on(quarter_bounds(previous_quarter(q))[0]),
                     backfilled=True)
        q = next_quarter(q)
    close_quarters(as_of)


# ---------------------------------------------------------------- cli

def main(argv=None):
    ap = argparse.ArgumentParser(description="Forward paper-trading record (see module docstring).")
    ap.add_argument("--as-of", type=date.fromisoformat, default=None, help="pretend today is YYYY-MM-DD")
    ap.add_argument("--strategies", default=",".join(DEFAULT_STRATEGIES),
                    help="comma-separated keys from backtest_round2.STRATEGIES")
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("open")
    o.add_argument("--allow-late", action="store_true")
    o.add_argument("--refresh-universe", action="store_true")
    sub.add_parser("close")
    sub.add_parser("status")
    b = sub.add_parser("backfill")
    b.add_argument("--from", dest="from_quarter", required=True)
    b.add_argument("--live", action="store_true", help="fetch from Yahoo per request instead of the cache")
    args = ap.parse_args(argv)
    as_of = args.as_of or date.today()
    strategies = [s for s in args.strategies.split(",") if s]

    if args.cmd == "open":
        open_quarter(as_of, strategies, allow_late=args.allow_late, refresh_universe=args.refresh_universe)
    elif args.cmd == "close":
        close_quarters(as_of)
    elif args.cmd == "status":
        status(as_of)
    elif args.cmd == "backfill":
        backfill(args.from_quarter, as_of, strategies, cached=not args.live)


if __name__ == "__main__":
    print(f"[{datetime.now():%Y-%m-%d %H:%M}] paper_portfolio {' '.join(sys.argv[1:])}", flush=True)
    main()
