"""
Day-trading research on intraday bars (flat every night).

Does any same-day strategy make money on US stocks once costs are paid?
Tested on yfinance bars, regular hours only (09:30-16:00 ET):

  1h bars, ~730 days (2024-01-29 on):
    - intraday momentum (Gao, Han, Li & Zhou 2018): sign of prior close ->
      10:30 return decides the direction of the 15:30 -> 16:00 trade
  5m bars, 60 days (2026-09-30 on):
    - intraday momentum, prior close -> 10:00 signal, 15:30 -> 16:00 trade
    - opening range breakout (OR = 5/15/30 min), stop at the far side of the
      range, exit at the close or at a 1R / 2R target; with and without the
      "stocks in play" filter of Zarattini, Barbon & Aziz (2024)
    - session-VWAP trend from 10:00, flat at 15:55
    - KDJ (9,3,3) 30/70 and MACD (12,26,9) crossovers, flat at the close,
      using stock_api_V2's own indicator code (app/services/technical_analysis.py)
  Baselines: buy-and-hold and "long every open, sell every close".

Rules for every strategy: a signal uses only bars that have closed; the
fill is the next bar's open (stops and targets fill at their price, or at
the bar's open if it gapped through); the stop is checked before the target
when both fall inside one bar. Days without a complete session (today's
live session, the half day after Thanksgiving) are dropped.

Costs are per side, in bps of notional: 0 (gross), 1, 3, 5, 10, and
"realistic" = 1 for ETFs, 2 for large caps, 5 for volatile names.

Statistics: t-stats are clustered by day (each day's trades are averaged
into one equal-weight portfolio return, then t across trading days that
had trades). Sharpe and drawdown use that daily portfolio over every
trading day in the window (0 on days without trades), so a strategy that
trades on few days is not flattered.

Usage:
    /usr/bin/python3 daytrade_research/daytrade_intraday.py            # from cache
    /usr/bin/python3 daytrade_research/daytrade_intraday.py --refresh  # re-download
    /usr/bin/python3 daytrade_research/daytrade_intraday.py --spotcheck
"""

import argparse
import os
import pickle
import sys
import time as _time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from app.services.technical_analysis import TechnicalAnalysis  # noqa: E402

CACHE_DIR = os.path.join(ROOT, ".backtest_cache")
CACHE_1H = os.path.join(CACHE_DIR, "intraday_1h.pkl")
CACHE_5M = os.path.join(CACHE_DIR, "intraday_5m.pkl")
OUT_SUMMARY = os.path.join(HERE, "daytrade_intraday_summary.csv")
OUT_YEARLY = os.path.join(HERE, "daytrade_intraday_momentum_yearly.csv")
OUT_GROWTH = os.path.join(HERE, "daytrade_intraday_growth.csv")

ETF = ["SPY", "QQQ", "IWM"]
LARGE = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "AMD",
         "NFLX", "JPM", "XOM", "UNH", "LLY", "COST", "WMT", "BAC", "ORCL", "CRM",
         "ADBE", "INTC", "MU", "QCOM", "PLTR", "UBER", "V", "MA", "HD", "CSCO",
         "KO"]
VOLATILE = ["AAOI", "ASTS", "SNDK", "SMCI", "MSTR", "COIN", "HOOD", "RKLB", "IONQ",
            "SOFI", "MARA", "RIOT", "UPST", "AFRM", "CVNA", "APP", "RIVN", "LCID",
            "RGTI", "QBTS", "OKLO", "SOUN", "NBIS", "CRWV"]
SYMBOLS = ETF + LARGE + VOLATILE
GROUP = {**{s: "etf" for s in ETF}, **{s: "large" for s in LARGE},
         **{s: "volatile" for s in VOLATILE}}
GROUPS = ["etf", "large", "volatile", "all"]
REALISTIC_BPS = {"etf": 1.0, "large": 2.0, "volatile": 5.0}
COSTS = [0, 1, 3, 5, 10, "realistic"]

IN_PLAY_TOP_N = 10      # names traded per day under the stocks-in-play filter
IN_PLAY_LOOKBACK = 14   # days of first-5-minute volume to compare against

GRID_5M = [f"{h:02d}:{m:02d}" for h in range(9, 16) for m in range(0, 60, 5)
           if (h, m) >= (9, 30)]                       # 09:30 ... 15:55, 78 bars
GRID_1H = ["09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"]


# ---------------------------------------------------------------- download

def _load(path):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return {}


def _save(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(data, f)
    os.replace(tmp, path)


def download(interval, period, path, refresh, batch_size=8):
    """Fetch symbols missing from the cache, in small batches with pauses.
    Whatever has been fetched is saved after every batch."""
    import yfinance as yf

    data = {} if refresh else _load(path)
    missing = [s for s in SYMBOLS if s not in data]
    if data and missing and not refresh:
        # running from cache: a symbol Yahoo would not serve last time
        # (NBIS has no 1h history) is not retried; --refresh retries it
        print(f"[{interval}] from cache; not in cache: {missing}")
        return data
    for attempt in range(5):
        if not missing:
            break
        print(f"[{interval}] fetching {len(missing)} symbols (attempt {attempt + 1})")
        for i in range(0, len(missing), batch_size):
            batch = missing[i:i + batch_size]
            try:
                raw = yf.download(batch, interval=interval, period=period, prepost=False,
                                  group_by="ticker", auto_adjust=False, progress=False,
                                  threads=False)
            except Exception as e:  # rate limit or network: back off, retry later
                print(f"  batch {batch} failed: {e}; sleeping")
                _time.sleep(30 * (attempt + 1))
                continue
            for s in batch:
                try:
                    sub = raw[s] if isinstance(raw.columns, pd.MultiIndex) else raw
                    sub = sub[["Open", "High", "Low", "Close", "Volume"]].dropna(
                        subset=["Open", "High", "Low", "Close"])
                except KeyError:
                    continue
                if len(sub):
                    data[s] = sub.tz_convert("America/New_York")
            _save(data, path)
            _time.sleep(2)
        missing = [s for s in SYMBOLS if s not in data]
        if missing:
            print(f"  still missing {missing}; sleeping before retry")
            _time.sleep(20 * (attempt + 1))
    if missing:
        print(f"[{interval}] gave up on {missing}")
    return data


# ---------------------------------------------------------------- panel

class Panel:
    """Bars as arrays of shape (symbols, days, bars-per-day). A symbol-day
    is valid only if its session is complete (first and last bar present,
    at most a few interior bars missing; those are filled flat)."""

    def __init__(self, data, grid, max_missing):
        self.grid = grid
        self.syms = [s for s in SYMBOLS if s in data]
        frames = {}
        dates = set()
        for s in self.syms:
            df = data[s].copy()
            df = df[~df.index.duplicated(keep="last")]
            hhmm = df.index.strftime("%H:%M")
            df = df[np.isin(hhmm, grid)]
            df["d"] = df.index.date
            df["t"] = df.index.strftime("%H:%M")
            frames[s] = df
            dates.update(df["d"].unique())
        self.dates = sorted(dates)
        nS, nD, nB = len(self.syms), len(self.dates), len(grid)
        didx = {d: i for i, d in enumerate(self.dates)}
        tidx = {t: i for i, t in enumerate(grid)}
        self.O, self.H, self.L, self.C, self.V = (np.full((nS, nD, nB), np.nan) for _ in range(5))
        self.valid = np.zeros((nS, nD), bool)
        for si, s in enumerate(self.syms):
            df = frames[s]
            for d, g in df.groupby("d"):
                cols = g["t"].map(tidx).values
                if g["t"].iloc[0] != grid[0] or g["t"].iloc[-1] != grid[-1]:
                    continue
                if nB - len(g) > max_missing:
                    continue
                di = didx[d]
                o = np.full(nB, np.nan); h = o.copy(); lo = o.copy(); c = o.copy(); v = np.zeros(nB)
                o[cols], h[cols], lo[cols], c[cols], v[cols] = (
                    g["Open"].values, g["High"].values, g["Low"].values,
                    g["Close"].values, g["Volume"].fillna(0).values)
                for j in range(nB):  # a missing bar: no trade, price stays put
                    if np.isnan(c[j]):
                        o[j] = h[j] = lo[j] = c[j] = c[j - 1]
                self.O[si, di], self.H[si, di], self.L[si, di], self.C[si, di], self.V[si, di] = o, h, lo, c, v
                self.valid[si, di] = True
        # keep only days on which most symbols have a complete session
        keep = self.valid.sum(0) >= 0.5 * nS
        self.dropped = [d for d, k in zip(self.dates, keep) if not k]
        self.dates = [d for d, k in zip(self.dates, keep) if k]
        for a in ("O", "H", "L", "C", "V"):
            setattr(self, a, getattr(self, a)[:, keep])
        self.valid = self.valid[:, keep]
        # previous session close (NaN if the symbol missed the previous day)
        self.prevC = np.full(self.valid.shape, np.nan)
        self.prevC[:, 1:] = np.where(self.valid[:, :-1], self.C[:, :-1, -1], np.nan)

    def j(self, hhmm):
        return self.grid.index(hhmm)


# ---------------------------------------------------------------- trades

def trade(rows, strat, variant, sym, date, direction, et, xt, ep, xp):
    rows.append((strat, variant, sym, GROUP[sym], date, int(direction), et, xt, ep, xp,
                 direction * (xp / ep - 1.0)))


TRADE_COLS = ["strategy", "variant", "symbol", "group", "date", "dir", "entry_time",
              "exit_time", "entry_px", "exit_px", "gross"]


def to_df(rows):
    return pd.DataFrame(rows, columns=TRADE_COLS)


def run_positions(P, pan, strat, variant, rows):
    """P[s, d, j] = position wanted after bar j closes (-1/0/+1). It is held
    through bar j+1, entered and exited at bar opens; anything still open in
    the last bar exits at that bar's close."""
    nB = len(pan.grid)
    for si, s in enumerate(pan.syms):
        for di in np.where(pan.valid[si])[0]:
            p = P[si, di]
            held = np.r_[0.0, p[:-1]]
            cur, ej = 0, None
            for jj in range(nB):
                h = held[jj]
                if h != cur:
                    if cur != 0:
                        trade(rows, strat, variant, s, pan.dates[di], cur, pan.grid[ej],
                              pan.grid[jj], pan.O[si, di, ej], pan.O[si, di, jj])
                    if h != 0:
                        ej = jj
                    cur = h
            if cur != 0:
                trade(rows, strat, variant, s, pan.dates[di], cur, pan.grid[ej], "16:00",
                      pan.O[si, di, ej], pan.C[si, di, -1])


def state_machine(enter_long, enter_short, exit_long, exit_short):
    """Per-day position from boolean event arrays (s, d, j); starts flat each day."""
    nS, nD, nB = enter_long.shape
    P = np.zeros((nS, nD, nB))
    cur = np.zeros((nS, nD))
    for jj in range(nB):
        nxt = cur.copy()
        nxt[(cur == 1) & exit_long[:, :, jj]] = 0
        nxt[(cur == -1) & exit_short[:, :, jj]] = 0
        nxt[enter_long[:, :, jj]] = 1
        nxt[enter_short[:, :, jj]] = -1
        P[:, :, jj] = nxt
        cur = nxt
    return P


# ---------------------------------------------------------------- strategies

def intraday_momentum(pan, sig_bar, entry_bar, strat, rows, late_from=None, late_to=None):
    """Direction = sign(close of sig_bar / previous close - 1), traded from
    entry_bar's open to the session close."""
    jsig, jent = pan.j(sig_bar), pan.j(entry_bar)
    r1 = pan.C[:, :, jsig] / pan.prevC - 1
    spy = pan.syms.index("SPY")
    r_late = None
    if late_from is not None:  # GHLZ second predictor: the half hour before the trade
        r_late = pan.C[:, :, pan.j(late_to)] / pan.O[:, :, pan.j(late_from)] - 1
    for si, s in enumerate(pan.syms):
        for di in np.where(pan.valid[si])[0]:
            ep, xp = pan.O[si, di, jent], pan.C[si, di, -1]
            own = np.sign(r1[si, di])
            if np.isfinite(own) and own != 0:
                trade(rows, strat, "own_sign", s, pan.dates[di], own, entry_bar, "16:00", ep, xp)
                if r_late is not None and np.sign(r_late[si, di]) == own:
                    trade(rows, strat, "own_sign_late_agrees", s, pan.dates[di], own,
                          entry_bar, "16:00", ep, xp)
            mkt = np.sign(r1[spy, di])
            if np.isfinite(mkt) and mkt != 0:
                trade(rows, strat, "spy_sign", s, pan.dates[di], mkt, entry_bar, "16:00", ep, xp)


def stocks_in_play(pan):
    """in_play[s, d]: top-N non-ETF names by first-5-minute volume relative to
    their own average over the previous 14 sessions (and RVOL >= 1)."""
    v0 = np.where(pan.valid, pan.V[:, :, 0], np.nan)
    nS, nD = v0.shape
    rvol = np.full((nS, nD), np.nan)
    for di in range(nD):
        lo = di - IN_PLAY_LOOKBACK
        if lo < 0:
            continue
        hist = v0[:, lo:di]
        ok = np.isfinite(hist).sum(1) >= IN_PLAY_LOOKBACK - 2
        avg = np.nanmean(np.where(np.isfinite(hist), hist, np.nan), axis=1)
        rvol[:, di] = np.where(ok & (avg > 0), v0[:, di] / avg, np.nan)
    for si, s in enumerate(pan.syms):
        if GROUP[s] == "etf":
            rvol[si] = np.nan
    sel = np.zeros((nS, nD), bool)
    for di in range(nD):
        r = rvol[:, di]
        cand = np.where(np.isfinite(r) & (r >= 1.0))[0]
        top = cand[np.argsort(-r[cand])][:IN_PLAY_TOP_N]
        sel[top, di] = True
    first_day = next((pan.dates[d] for d in range(nD) if np.isfinite(rvol[:, d]).any()), None)
    return sel, rvol, first_day


def orb(pan, rows, in_play):
    nB = len(pan.grid)
    for or_min in (5, 15, 30):
        k = or_min // 5
        for si, s in enumerate(pan.syms):
            for di in np.where(pan.valid[si])[0]:
                H, L, C, O = pan.H[si, di], pan.L[si, di], pan.C[si, di], pan.O[si, di]
                orh, orl = H[:k].max(), L[:k].min()
                direction, jsig = 0, None
                for jj in range(k, nB - 1):  # signal on a closed bar; entry next open
                    if C[jj] > orh:
                        direction, jsig = 1, jj
                        break
                    if C[jj] < orl:
                        direction, jsig = -1, jj
                        break
                if not direction:
                    continue
                je = jsig + 1
                ep = O[je]
                stop = orl if direction == 1 else orh
                risk = direction * (ep - stop)
                if risk <= 0:  # opened beyond the stop: no trade
                    continue
                for exit_rule, mult in (("close", None), ("1R", 1.0), ("2R", 2.0)):
                    target = None if mult is None else ep + direction * mult * risk
                    xp, xt = C[-1], "16:00"
                    for jj in range(je, nB):
                        if direction == 1:
                            if L[jj] <= stop:
                                xp, xt = min(O[jj], stop), pan.grid[jj]
                                break
                            if target is not None and H[jj] >= target:
                                xp, xt = max(O[jj], target), pan.grid[jj]
                                break
                        else:
                            if H[jj] >= stop:
                                xp, xt = max(O[jj], stop), pan.grid[jj]
                                break
                            if target is not None and L[jj] <= target:
                                xp, xt = min(O[jj], target), pan.grid[jj]
                                break
                    v = f"OR{or_min}_{exit_rule}"
                    trade(rows, "orb", v, s, pan.dates[di], direction, pan.grid[je], xt, ep, xp)
                    if in_play[si, di]:
                        trade(rows, "orb_in_play", v, s, pan.dates[di], direction,
                              pan.grid[je], xt, ep, xp)


def vwap_trend(pan, rows):
    tp = (pan.H + pan.L + pan.C) / 3
    vol = np.where(pan.V > 0, pan.V, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        vwap = np.cumsum(tp * vol, axis=2) / np.cumsum(vol, axis=2)
    side = np.sign(pan.C - vwap)
    j0, j1 = pan.j("09:55"), pan.j("15:45")  # first signal at the 10:00 close; flat at 15:55
    nB = len(pan.grid)
    P_ls = np.zeros_like(side)
    cur = np.zeros(side.shape[:2])
    for jj in range(nB):
        if j0 <= jj <= j1:
            sj = np.nan_to_num(side[:, :, jj])
            cur = np.where(sj != 0, sj, cur)
            P_ls[:, :, jj] = cur
    P_lo = np.where(P_ls > 0, 1.0, 0.0)
    run_positions(P_ls, pan, "vwap_trend", "long_short_flip", rows)
    run_positions(P_lo, pan, "vwap_trend", "long_only", rows)
    return vwap


def indicators(pan):
    """MACD histogram and KDJ K/D from the repo's TechnicalAnalysis, computed
    on each symbol's continuous regular-hours 5m series (warm-up crosses
    days, as on a chart; every value uses only bars up to that bar)."""
    ta = TechnicalAnalysis()
    shp = pan.C.shape
    hist, K, D = (np.full(shp, np.nan) for _ in range(3))
    for si in range(len(pan.syms)):
        days = np.where(pan.valid[si])[0]
        if len(days) < 3:
            continue
        df = pd.DataFrame({
            "Open": pan.O[si, days].ravel(), "High": pan.H[si, days].ravel(),
            "Low": pan.L[si, days].ravel(), "Close": pan.C[si, days].ravel()})
        h = ta.get_macd_histogram_series(df)
        k, d, _ = ta.get_kdj_series(df)
        hist[si, days] = h.values.reshape(len(days), -1)
        K[si, days] = k.values.reshape(len(days), -1)
        D[si, days] = d.values.reshape(len(days), -1)
    return hist, K, D


def indicator_strategies(pan, rows):
    hist, K, D = indicators(pan)
    # skip the first two days: indicator warm-up
    warm = np.zeros(pan.valid.shape, bool)
    for si in range(len(pan.syms)):
        days = np.where(pan.valid[si])[0]
        warm[si, days[:2]] = True
    hist[warm] = np.nan
    K[warm] = np.nan
    prev = np.full(hist.shape, np.nan)  # previous bar's histogram (yesterday's last bar at j=0)
    flat = hist.reshape(hist.shape[0], -1)
    pf = np.full(flat.shape, np.nan)
    pf[:, 1:] = flat[:, :-1]
    prev = pf.reshape(hist.shape)
    prev2f = np.full(flat.shape, np.nan)
    prev2f[:, 2:] = flat[:, :-2]
    prev2 = prev2f.reshape(hist.shape)
    with np.errstate(invalid="ignore"):
        up = (prev < 0) & (hist > 0)
        dn = (prev > 0) & (hist < 0)
        # repo's MACD sell rule: histogram peaked above zero
        peak = (prev2 < prev) & (prev > hist) & (prev > 0)
        oversold = (K < 30) & (D < 30)
        overbought = (K > 70) & (D > 70)
    none = np.zeros_like(up)
    run_positions(state_machine(up, dn, dn, up), pan, "macd_5m", "cross_long_short", rows)
    run_positions(state_machine(up, none, dn, none), pan, "macd_5m", "cross_long_only", rows)
    run_positions(state_machine(up, none, peak, none), pan, "macd_5m", "repo_rule_long_only", rows)
    run_positions(state_machine(oversold, overbought, overbought, oversold), pan, "kdj_5m",
                  "30_70_long_short", rows)
    run_positions(state_machine(oversold, none, overbought, none), pan, "kdj_5m",
                  "30_70_long_only", rows)


def open_to_close(pan, strat, rows):
    for si, s in enumerate(pan.syms):
        for di in np.where(pan.valid[si])[0]:
            trade(rows, strat, "long_open_to_close", s, pan.dates[di], 1, pan.grid[0], "16:00",
                  pan.O[si, di, 0], pan.C[si, di, -1])


# ---------------------------------------------------------------- statistics

def cost_bps(groups, cost):
    if cost == "realistic":
        return groups.map(REALISTIC_BPS).values
    return np.full(len(groups), float(cost))


def daily_portfolio(tr, calendar):
    """Equal weight across the symbols traded that day; a symbol's trades
    on one day (flips) share one capital slot, so they are summed."""
    sd = tr.groupby(["date", "symbol"])["net"].sum()
    day = sd.groupby(level="date").mean()
    return day, day.reindex(calendar, fill_value=0.0)


def stats(day_traded, day_all):
    n = len(day_traded)
    t = np.nan
    if n > 2 and day_traded.std(ddof=1) > 0:
        t = day_traded.mean() / (day_traded.std(ddof=1) / np.sqrt(n))
    g = (1 + day_all).cumprod()
    sharpe = day_all.mean() / day_all.std(ddof=1) * np.sqrt(252) if day_all.std(ddof=1) > 0 else np.nan
    dd = (g / g.cummax() - 1).min()
    return t, g.iloc[-1] - 1, sharpe, dd


def summarize(trades, calendar, window, data_label, groups=GROUPS, costs=COSTS):
    out = []
    cal = pd.Index(calendar)
    for (strat, var), tr0 in trades.groupby(["strategy", "variant"], sort=False):
        for grp in groups:
            tr = tr0 if grp == "all" else tr0[tr0["group"] == grp]
            if tr.empty:
                continue
            for c in costs:
                tr = tr.assign(net=tr["gross"] - 2 * cost_bps(tr["group"], c) / 1e4)
                day_tr, day_all = daily_portfolio(tr, cal)
                t, tot, sh, dd = stats(day_tr, day_all)
                out.append(dict(
                    strategy=strat, variant=var, group=grp, cost_bps_per_side=c,
                    realistic=(c == "realistic"), data=data_label,
                    trades=len(tr), symbols=tr["symbol"].nunique(),
                    days_traded=len(day_tr), trades_per_day=len(tr) / len(cal),
                    avg_net_bps=tr["net"].mean() * 1e4, hit_rate=(tr["net"] > 0).mean(),
                    t_clustered=t, total_return=tot, sharpe=sh, max_dd=dd,
                    window=window, n_days=len(cal)))
    return out


def buy_and_hold(pan, data_label, window):
    """Equal-weight, rebalanced daily, from the first day's open to the last
    close; one round trip of costs per symbol."""
    rows, series = [], {}
    cal = pd.Index(pan.dates)
    r = np.where(pan.valid, pan.C[:, :, -1] / pan.prevC - 1, np.nan)
    r[:, 0] = pan.C[:, 0, -1] / pan.O[:, 0, 0] - 1
    for grp in GROUPS + ["SPY"]:
        idx = [i for i, s in enumerate(pan.syms)
               if (grp == "all" or GROUP[s] == grp or (grp == "SPY" and s == "SPY"))]
        if grp == "SPY":
            idx = [pan.syms.index("SPY")]
        sub = pd.DataFrame(r[idx].T, index=cal)
        for c in COSTS:
            if c == "realistic":
                cb = np.mean([REALISTIC_BPS[GROUP[pan.syms[i]]] for i in idx])
            else:
                cb = float(c)
            day = sub.mean(axis=1, skipna=True).fillna(0.0)
            day.iloc[0] -= cb / 1e4
            day.iloc[-1] -= cb / 1e4
            t, tot, sh, dd = stats(day, day)
            per_sym = (1 + sub).prod() - 1 - 2 * cb / 1e4
            rows.append(dict(
                strategy="baseline_buy_and_hold", variant="equal_weight_daily_rebal",
                group=grp, cost_bps_per_side=c, realistic=(c == "realistic"), data=data_label,
                trades=len(idx), symbols=len(idx), days_traded=len(cal), trades_per_day=np.nan,
                avg_net_bps=per_sym.mean() * 1e4, hit_rate=(per_sym > 0).mean(),
                t_clustered=t, total_return=tot, sharpe=sh, max_dd=dd,
                window=window, n_days=len(cal)))
            if grp == "SPY" and c == 0:
                series = (1 + day).cumprod()
    return rows, series


def growth_series(trades, calendar, cost="realistic"):
    tr = trades.assign(net=trades["gross"] - 2 * cost_bps(trades["group"], cost) / 1e4)
    _, day_all = daily_portfolio(tr, pd.Index(calendar))
    return (1 + day_all).cumprod()


# ---------------------------------------------------------------- spot checks

def spotcheck(pan, trades, n=6, seed=7):
    rng = np.random.default_rng(seed)
    picks = trades.iloc[rng.choice(len(trades), size=min(n, len(trades)), replace=False)]
    for _, t in picks.iterrows():
        si, di = pan.syms.index(t.symbol), pan.dates.index(t.date)
        print(f"\n{t.strategy}/{t.variant} {t.symbol} {t.date} dir={t.dir:+d} "
              f"entry {t.entry_time} @ {t.entry_px:.4f} exit {t.exit_time} @ {t.exit_px:.4f} "
              f"gross {t.gross * 1e4:.1f} bps; prev close {pan.prevC[si, di]:.4f}")
        je = pan.j(t.entry_time)
        lo, hi = max(0, je - 3), min(len(pan.grid), je + 3)
        for jj in list(range(0, 2)) + list(range(lo, hi)) + [len(pan.grid) - 1]:
            print(f"   {pan.grid[jj]} O {pan.O[si, di, jj]:.4f} H {pan.H[si, di, jj]:.4f} "
                  f"L {pan.L[si, di, jj]:.4f} C {pan.C[si, di, jj]:.4f} V {pan.V[si, di, jj]:.0f}")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download all bars")
    ap.add_argument("--spotcheck", action="store_true", help="print random trades with their bars")
    args = ap.parse_args()

    d1h = download("1h", "730d", CACHE_1H, args.refresh)
    d5m = download("5m", "60d", CACHE_5M, args.refresh)

    p1 = Panel(d1h, GRID_1H, max_missing=0)
    p5 = Panel(d5m, GRID_5M, max_missing=6)
    w1 = f"{p1.dates[0]}..{p1.dates[-1]}"
    w5 = f"{p5.dates[0]}..{p5.dates[-1]}"
    print(f"1h: {len(p1.syms)} symbols, {len(p1.dates)} days {w1}, "
          f"{p1.valid.sum()} symbol-days; dropped days {p1.dropped[:5]}...")
    print(f"5m: {len(p5.syms)} symbols, {len(p5.dates)} days {w5}, "
          f"{p5.valid.sum()} symbol-days; dropped days {p5.dropped}")

    # data sanity: big prior-close -> 10:30 moves (splits would show here)
    r1 = p1.C[:, :, 0] / p1.prevC - 1
    big = np.argwhere(np.abs(r1) > 0.35)
    for si, di in big:
        print(f"  check: {p1.syms[si]} {p1.dates[di]} prior close -> 10:30 {r1[si, di]:+.1%}")

    # ---- 1h: intraday momentum over ~2 years
    rows1 = []
    intraday_momentum(p1, "09:30", "15:30", "intraday_momentum_1h", rows1,
                      late_from="14:30", late_to="14:30")
    open_to_close(p1, "baseline_open_to_close_1h", rows1)
    tr1 = to_df(rows1)

    # ---- 5m: everything else over 60 days
    rows5 = []
    intraday_momentum(p5, "09:55", "15:30", "intraday_momentum_5m", rows5,
                      late_from="15:00", late_to="15:25")
    in_play, rvol, ip_start = stocks_in_play(p5)
    orb(p5, rows5, in_play)
    vwap_trend(p5, rows5)
    indicator_strategies(p5, rows5)
    open_to_close(p5, "baseline_open_to_close_5m", rows5)
    tr5 = to_df(rows5)

    summary = summarize(tr1, p1.dates, w1, "1h")
    summary += summarize(tr5, p5.dates, w5, "5m")
    # in-play needs 14 days of history: score it, and plain ORB, on that sub-window too
    ip_cal = [d for d in p5.dates if d >= ip_start]
    w_ip = f"{ip_cal[0]}..{ip_cal[-1]}"
    orb_sub = tr5[(tr5.strategy == "orb") & (tr5.date >= ip_start)].assign(strategy="orb_same_window_as_in_play")
    summary += summarize(orb_sub, ip_cal, w_ip, "5m")
    summary = [r for r in summary if not (r["strategy"] == "orb_in_play")]
    summary += summarize(tr5[tr5.strategy == "orb_in_play"], ip_cal, w_ip, "5m")
    bh1, spy1 = buy_and_hold(p1, "1h", w1)
    bh5, spy5 = buy_and_hold(p5, "5m", w5)
    summary = pd.DataFrame(summary + bh1 + bh5)
    for c in ("avg_net_bps", "t_clustered", "sharpe"):
        summary[c] = summary[c].round(2)
    for c in ("trades_per_day", "hit_rate", "total_return", "max_dd"):
        summary[c] = summary[c].round(4)
    summary.to_csv(OUT_SUMMARY, index=False)

    # ---- 1h momentum by year and by half
    yearly = []
    mom = tr1[tr1.strategy.isin(["intraday_momentum_1h", "baseline_open_to_close_1h"])]
    half = len(p1.dates) // 2
    periods = [(str(y), [d for d in p1.dates if d.year == y]) for y in sorted({d.year for d in p1.dates})]
    periods += [("first_half", p1.dates[:half]), ("second_half", p1.dates[half:])]
    for label, cal in periods:
        sub = mom[mom.date.isin(set(cal))]
        for r in summarize(sub, cal, f"{cal[0]}..{cal[-1]}", "1h"):
            r["period"] = label
            yearly.append(r)
    yearly = pd.DataFrame(yearly)
    yearly = yearly[["period"] + [c for c in yearly.columns if c != "period"]]
    yearly.round(4).to_csv(OUT_YEARLY, index=False)

    # ---- growth of $1: best two 5m strategies and best 1h momentum, at realistic cost
    real = summary[(summary.realistic) & (~summary.strategy.str.startswith("baseline"))
                   & (summary.trades >= 30) & (summary.group != "all")]
    best5 = (real[(real.data == "5m") & (real.strategy != "orb_same_window_as_in_play")]
             .sort_values("sharpe", ascending=False)
             .drop_duplicates("strategy").head(2))  # two different strategies
    best1 = real[real.data == "1h"].sort_values("sharpe", ascending=False).head(1)
    g = []
    for _, b in pd.concat([best5, best1]).iterrows():
        src = tr1 if b.data == "1h" else tr5
        tr = src[(src.strategy == b.strategy) & (src.variant == b.variant) & (src.group == b.group)]
        cal = ip_cal if b.strategy == "orb_in_play" else (p1.dates if b.data == "1h" else p5.dates)
        s = growth_series(tr, cal)
        g.append(pd.DataFrame({"date": s.index, "series": f"{b.strategy}/{b.variant}/{b.group}",
                               "growth": s.values}))
    g.append(pd.DataFrame({"date": spy1.index, "series": "SPY_buy_and_hold_1h_window", "growth": spy1.values}))
    g.append(pd.DataFrame({"date": spy5.index, "series": "SPY_buy_and_hold_5m_window", "growth": spy5.values}))
    pd.concat(g).round(6).to_csv(OUT_GROWTH, index=False)

    # ---- console digest at realistic cost
    show = summary[summary.cost_bps_per_side.isin([0, "realistic"]) & (summary.group != "all")]
    piv = show.pivot_table(index=["data", "strategy", "variant", "group"], columns="cost_bps_per_side",
                           values=["avg_net_bps", "t_clustered"], aggfunc="first")
    with pd.option_context("display.max_rows", 500, "display.width", 200):
        print(piv.round(2))
        print("\nin-play window:", w_ip, "| growth series:", [x.series.iloc[0] for x in g])

    if args.spotcheck:
        spotcheck(p5, tr5[tr5.strategy.isin(["orb", "vwap_trend", "kdj_5m", "intraday_momentum_5m"])])
        spotcheck(p1, tr1[tr1.strategy == "intraday_momentum_1h"], n=2)


if __name__ == "__main__":
    main()
