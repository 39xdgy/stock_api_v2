"""
Does day trading (in at the open, out at the same day's close, flat
overnight) work on S&P 500 stocks? Daily-bar test, 2015-01 to 2026-09.

Every trade enters at the day's open and exits at that day's close. Signals
use only what is known at the open: prior days' OHLCV and today's open.

Strategies
  baselines   SPY open->close, SPY close->open (overnight), SPY buy-and-hold,
              equal-weight open->close of every point-in-time member
  gap_go      long members whose gap (open / prior close - 1) >= X
  gap_fade    short members whose gap >= X
  gapdown_buy long members whose gap <= -X
  reversal    buy the N worst prior-day performers, short the N best, or both

Gap strategies are run with X in 2/3/4/6% and three filters known at the
open: none, |gap| >= the stock's 20-day ATR%, and top half of members by
20-day average dollar volume.

Each day's triggered trades are equal-weighted (cash on days with none).
Costs are a round trip per trade: 0, 10, 20, 40 bps. Short borrow is ignored.
Settings are chosen in-sample (2015-2020, highest Sharpe net of 10 bps) and
reported out of sample (2021-2026-09).

Membership: backtest_sp500_pit.members_on, rebuilt for every trading day.
Prices: .backtest_cache/sp500_long_prices.pkl (yfinance, auto-adjusted).

Usage:
    python3 daytrade_research/daytrade_daily.py
"""

import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
import backtest_sp500_pit as pit  # noqa: E402  (chdirs to REPO)

PRICES = os.path.join(REPO, ".backtest_cache", "sp500_long_prices.pkl")
OUT_SUMMARY = os.path.join(HERE, "daytrade_daily_summary.csv")
OUT_YEARLY = os.path.join(HERE, "daytrade_daily_yearly.csv")
OUT_GROWTH = os.path.join(HERE, "daytrade_daily_growth.csv")
OUT_FLAGGED = os.path.join(HERE, "daytrade_daily_flagged_bars.csv")

START, END = "2015-01-01", "2026-09-30"
SAMPLES = {"in_sample": ("2015-01-01", "2020-12-31"),
           "out_of_sample": ("2021-01-01", "2026-09-30"),
           "full": (START, END),
           "full_ex_2020": (START, END)}     # robustness: 2020 dropped
# Bars checked by hand and dropped: the adjusted series is wrong there.
BAD_BARS = [("DHR", "2016-07-05")]   # Fortive spin-off: adjusted gap +55%, real DHR fell ~20%
COSTS = [0, 10, 20, 40]          # round-trip bps per trade
SELECT_COST = 10
MIN_IS_TRADES = 100
GAPS = [0.02, 0.03, 0.04, 0.06]
FILTERS = ["none", "atr", "liq"]
NS = [5, 10]
ANN = 252


# ------------------------------------------------------------------ data

def load_panels():
    with open(PRICES, "rb") as f:
        raw = pickle.load(f)
    raw = {k: v for k, v in raw.items() if len(v)}
    spy = raw["SPY"]
    dates = spy.index[(spy.index >= "2014-01-01") & (spy.index <= END)]
    stocks = sorted(k for k in raw if k != "SPY")
    panel = {f: pd.DataFrame({s: raw[s][f] for s in stocks}).reindex(dates)
             for f in ["Open", "High", "Low", "Close", "Volume"]}
    return panel, spy.reindex(dates), len(raw)


def membership(dates, cols):
    """Point-in-time membership for every day, same rule as pit.members_on."""
    current = {pit.yahoo(t) for t in pd.read_csv(pit.CONSTITUENTS_CSV)["ticker"]}
    changes = pd.read_csv(pit.CHANGES_CSV, parse_dates=["date"]).sort_values("date", ascending=False)
    changes = changes.reset_index(drop=True)
    m, i = set(current), 0
    out = {}
    for d in sorted(dates, reverse=True):
        while i < len(changes) and changes.loc[i, "date"] > d:
            c = changes.loc[i]
            if isinstance(c["added"], str):
                m.discard(pit.yahoo(c["added"]))
            if isinstance(c["removed"], str):
                m.add(pit.yahoo(c["removed"]))
            i += 1
        out[d] = frozenset(m)
    for d in [dates[300], dates[1500], dates[-1]]:   # agrees with the shared helper
        assert out[d] == pit.members_on(d, current, changes), d
    mask = pd.DataFrame(False, index=dates, columns=cols)
    for d in dates:
        mask.loc[d, [s for s in out[d] if s in mask.columns]] = True
    n_members = pd.Series({d: len(out[d]) for d in dates})
    return mask, n_members


def clean_mask(O, H, L, C, V):
    """True where a bar is usable; plus a table of flagged extreme bars."""
    good = (O > 0) & (C > 0) & (H > 0) & (L > 0) & (V > 0) & (H >= L)
    good &= (O <= H * 1.001) & (O >= L * 0.999) & (C <= H * 1.001) & (C >= L * 0.999)
    gap = O / C.shift(1) - 1
    idr = C / O - 1
    # A >50% gap or intraday move must still be there 5 days later (otherwise
    # it is most likely a bad print or a mis-applied split/spin-off factor).
    later = C.shift(-5) / C.shift(1) - 1
    big = (gap.abs() > 0.5) | (idr.abs() > 0.5)
    unconfirmed = big & ~((np.sign(later) == np.sign(gap)) & (later.abs() > 0.25))
    flagged = big.stack()
    flagged = flagged[flagged].index
    rows = [{"date": d.date(), "symbol": s, "prev_close": C.shift(1).at[d, s], "open": O.at[d, s],
             "close": C.at[d, s], "gap_pct": 100 * gap.at[d, s], "open_to_close_pct": 100 * idr.at[d, s],
             "close_5d_later_vs_prev_pct": 100 * later.at[d, s], "dropped": bool(unconfirmed.at[d, s])}
            for d, s in flagged]
    good &= ~unconfirmed
    for sym, d in BAD_BARS:
        if sym in good.columns and pd.Timestamp(d) in good.index:
            good.at[pd.Timestamp(d), sym] = False
    return good, pd.DataFrame(rows)


# ------------------------------------------------------------------ metrics

def max_dd(r):
    g = np.cumprod(1 + r)
    return float((g / np.maximum.accumulate(np.concatenate([[1.0], g]))[1:] - 1).min())


def port_stats(r):
    r = np.asarray(r, float)
    n = len(r)
    growth = float(np.prod(1 + r))
    sd = r.std(ddof=1)
    return {"cagr_pct": 100 * (growth ** (ANN / n) - 1), "ann_vol_pct": 100 * sd * np.sqrt(ANN),
            "sharpe": r.mean() / sd * np.sqrt(ANN) if sd > 0 else np.nan,
            "max_dd_pct": 100 * max_dd(r), "growth_of_1": growth}


def day_t(day_means):
    x = day_means.dropna()
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else np.nan


# ------------------------------------------------------------------ main

def main():
    pd.set_option("display.width", 250)
    panel, spy, n_syms = load_panels()
    O, H, L, C, V = (panel[k] for k in ["Open", "High", "Low", "Close", "Volume"])
    dates = O.index
    mask, n_members = membership(dates, O.columns)
    good, flagged = clean_mask(O, H, L, C, V)
    flagged.round(2).to_csv(OUT_FLAGGED, index=False)

    gap = O / C.shift(1) - 1
    idr = C / O - 1
    prior = C.shift(1) / C.shift(2) - 1
    tr = pd.concat([H - L, (H - C.shift(1)).abs(), (L - C.shift(1)).abs()]).groupby(level=0).max()
    tr = tr.reindex(dates)
    atr_pct = (tr.rolling(20, min_periods=15).mean() / C).shift(1)      # known at the open
    dollar_vol = (C * V).rolling(20, min_periods=15).mean().shift(1)

    tradable = mask & good & good.shift(1, fill_value=False) & good.shift(2, fill_value=False)
    tradable &= gap.notna() & idr.notna()
    tradable.loc[tradable.index < START] = False
    liq_rank = dollar_vol.where(tradable).rank(axis=1, pct=True)

    cov = pd.DataFrame({"members": n_members, "tradable": tradable.sum(axis=1)}).loc[START:]
    cov["missing_pct"] = 100 * (1 - cov.tradable / cov.members)
    print(f"{n_syms} symbols with prices; tradable share of point-in-time members by year:")
    print(cov.groupby(cov.index.year).missing_pct.mean().round(1).to_string())
    if len(flagged):
        print(f"\n{len(flagged)} member-or-not bars with |gap| or |open->close| > 50%; "
              f"{int(flagged.dropped.sum())} unconfirmed ones dropped (see {os.path.basename(OUT_FLAGGED)})")
        fm = flagged[[bool(mask.at[pd.Timestamp(d), s]) for d, s in zip(flagged.date, flagged.symbol)]]
        print("Of these, on member days:")
        print(fm.round(1).to_string(index=False))

    # -------------------------------------------------- trade definitions
    # Each strategy: (family, setting, side matrix: +1 long / -1 short / 0 none)
    strategies = []
    for x in GAPS:
        for flt in FILTERS:
            f_ok = {"none": tradable,
                    "atr": tradable & (gap.abs() >= atr_pct),
                    "liq": tradable & (liq_rank >= 0.5)}[flt]
            tag = f"gap{int(x * 100)}_{flt}"
            strategies.append(("gap_go", tag, (f_ok & (gap >= x)).astype(int)))
            strategies.append(("gap_fade", tag, -(f_ok & (gap >= x)).astype(int)))
            strategies.append(("gapdown_buy", tag, (f_ok & (gap <= -x)).astype(int)))
    pr = prior.where(tradable)
    rank_lo = pr.rank(axis=1, method="first")
    rank_hi = pr.rank(axis=1, method="first", ascending=False)
    for n in NS:
        lo, hi = (rank_lo <= n), (rank_hi <= n)
        strategies.append(("reversal", f"long_worst{n}", lo.astype(int)))
        strategies.append(("reversal", f"short_best{n}", -hi.astype(int)))
        strategies.append(("reversal", f"long_short{n}", lo.astype(int) - hi.astype(int)))

    # -------------------------------------------------- baselines
    spy_oc = (spy.Close / spy.Open - 1)
    spy_on = (spy.Open / spy.Close.shift(1) - 1)
    spy_bh = (spy.Close / spy.Close.shift(1) - 1)
    ew_oc = idr.where(tradable).mean(axis=1)
    win = dates[(dates >= START) & (dates <= END)]
    base = {"SPY_buy_hold": spy_bh, "SPY_open_to_close": spy_oc, "SPY_overnight": spy_on,
            "EW_members_open_to_close": ew_oc}
    base = {k: v.reindex(win).fillna(0) for k, v in base.items()}

    # SPY decomposition check: (1+on)(1+oc) == 1+bh
    chk = ((1 + base["SPY_overnight"]) * (1 + base["SPY_open_to_close"]) - 1 - base["SPY_buy_hold"]).abs().max()
    assert chk < 1e-9, chk

    def sample_slice(s):
        a, b = SAMPLES[s]
        idx = win[(win >= a) & (win <= b)]
        return idx[idx.year != 2020] if s == "full_ex_2020" else idx

    summary, yearly, daily_net10, trades_all = [], [], {}, {}
    for name, r in base.items():
        for cost in ([0] if name == "SPY_buy_hold" else COSTS):
            rn = r - (cost / 1e4 if name != "SPY_buy_hold" else 0)
            for s in SAMPLES:
                idx = sample_slice(s)
                summary.append({"family": "baseline", "strategy": name, "setting": "", "cost_bps": cost,
                                "sample": s, "start": idx[0].date(), "end": idx[-1].date(),
                                "n_trades": len(idx), "trades_per_year": ANN, "active_days_pct": 100,
                                "avg_trade_pct": 100 * rn.loc[idx].mean(),
                                "hit_rate_pct": 100 * (rn.loc[idx] > 0).mean(),
                                "avg_day_pct": 100 * rn.loc[idx].mean(),
                                "t_stat_day": day_t(rn.loc[idx]),
                                **port_stats(rn.loc[idx].values)})
            for y, g in rn.groupby(rn.index.year):
                yearly.append({"family": "baseline", "strategy": name, "setting": "", "cost_bps": cost,
                               "year": y, "return_pct": 100 * (np.prod(1 + g) - 1), "n_trades": len(g)})

    for fam, tag, side in strategies:
        side = side.reindex(win)
        active = side != 0
        tret = (idr.reindex(win) * side).where(active)                 # gross per-trade return
        n_day = active.sum(axis=1)
        trades_all[(fam, tag)] = tret
        for cost in COSTS:
            tnet = tret - cost / 1e4
            day_mean = tnet.mean(axis=1)                                # NaN on no-trade days
            port = day_mean.fillna(0)
            if cost == SELECT_COST:
                daily_net10[(fam, tag)] = port
            for s in SAMPLES:
                idx = sample_slice(s)
                t = tnet.loc[idx].stack()
                years = len(idx) / ANN
                summary.append({"family": fam, "strategy": fam, "setting": tag, "cost_bps": cost,
                                "sample": s, "start": idx[0].date(), "end": idx[-1].date(),
                                "n_trades": len(t), "trades_per_year": len(t) / years,
                                "active_days_pct": 100 * (n_day.loc[idx] > 0).mean(),
                                "avg_trade_pct": 100 * t.mean() if len(t) else np.nan,
                                "hit_rate_pct": 100 * (t > 0).mean() if len(t) else np.nan,
                                "avg_day_pct": 100 * day_mean.loc[idx].mean(),
                                "t_stat_day": day_t(day_mean.loc[idx]),
                                **port_stats(port.loc[idx].values)})
            for y, g in port.groupby(port.index.year):
                yearly.append({"family": fam, "strategy": fam, "setting": tag, "cost_bps": cost, "year": y,
                               "return_pct": 100 * (np.prod(1 + g) - 1),
                               "n_trades": int(n_day[n_day.index.year == y].sum())})

    S = pd.DataFrame(summary)
    # Benchmarks over the same window, for every row
    bench = S[(S.family == "baseline") & (S.cost_bps == 0)].set_index(["strategy", "sample"])
    S["spy_bh_cagr_pct"] = S["sample"].map(lambda s: bench.loc[("SPY_buy_hold", s), "cagr_pct"])
    S["spy_bh_growth"] = S["sample"].map(lambda s: bench.loc[("SPY_buy_hold", s), "growth_of_1"])
    S["spy_bh_sharpe"] = S["sample"].map(lambda s: bench.loc[("SPY_buy_hold", s), "sharpe"])
    S["spy_oc_growth"] = S["sample"].map(lambda s: bench.loc[("SPY_open_to_close", s), "growth_of_1"])
    S["cagr_minus_spy_bh"] = S.cagr_pct - S.spy_bh_cagr_pct

    # -------------------------------------------------- in-sample choice per family
    S["chosen_in_sample"] = False
    chosen = {}
    is_rows = S[(S["sample"] == "in_sample") & (S.cost_bps == SELECT_COST) & (S.family != "baseline")
                & (S.n_trades >= MIN_IS_TRADES)]
    for fam, g in is_rows.groupby("family"):
        best = g.sort_values("sharpe", ascending=False).iloc[0]
        chosen[fam] = best.setting
        S.loc[(S.family == fam) & (S.setting == best.setting), "chosen_in_sample"] = True
    S.round(4).to_csv(OUT_SUMMARY, index=False)

    Y = pd.DataFrame(yearly)
    Y["chosen_in_sample"] = [chosen.get(f) == st for f, st in zip(Y.family, Y.setting)]
    Y.round(3).to_csv(OUT_YEARLY, index=False)

    # -------------------------------------------------- growth curves
    top = (S[(S["sample"] == "in_sample") & (S.cost_bps == SELECT_COST) & S.chosen_in_sample]
           .sort_values("sharpe", ascending=False).head(3))
    curves = {k: (1 + base[k]).cumprod() for k in ["SPY_buy_hold", "SPY_open_to_close", "SPY_overnight"]}
    for _, r in top.iterrows():
        curves[f"{r.family}_{r.setting}_net10"] = (1 + daily_net10[(r.family, r.setting)]).cumprod()
    G = pd.concat([pd.DataFrame({"date": v.index.date, "series": k, "growth": v.values}) for k, v in curves.items()])
    G.round(5).to_csv(OUT_GROWTH, index=False)

    # -------------------------------------------------- print
    cols = ["strategy", "setting", "cost_bps", "n_trades", "trades_per_year", "avg_trade_pct", "avg_day_pct",
            "hit_rate_pct",
            "t_stat_day", "cagr_pct", "ann_vol_pct", "sharpe", "max_dd_pct", "growth_of_1", "spy_bh_growth"]
    for s in ["in_sample", "out_of_sample", "full"]:
        print(f"\n=== {s} {SAMPLES[s]} -- baselines")
        print(S[(S.family == "baseline") & (S["sample"] == s) & S.cost_bps.isin([0, 10])][cols]
              .round(3).to_string(index=False))
    print("\n=== in-sample 2015-2020, all settings, net 10 bps")
    print(S[(S.family != "baseline") & (S["sample"] == "in_sample") & (S.cost_bps == 10)][cols]
          .round(3).to_string(index=False))
    print("\n=== full 2015-2026, all settings, gross")
    print(S[(S.family != "baseline") & (S["sample"] == "full") & (S.cost_bps == 0)][cols]
          .round(3).to_string(index=False))
    print("\n=== chosen in-sample settings: in vs out of sample, by cost")
    ch = S[S.chosen_in_sample].sort_values(["family", "sample", "cost_bps"])
    print(ch[["sample"] + cols].round(3).to_string(index=False))
    print("\n=== chosen settings, yearly net 10 bps (%)")
    yy = Y[((Y.chosen_in_sample) | (Y.family == "baseline")) & (Y.cost_bps.isin([0]) | (Y.family != "baseline"))]
    yy = yy[(yy.cost_bps == 10) | ((yy.family == "baseline") & (yy.cost_bps == 0))]
    print(yy.assign(k=yy.strategy + " " + yy.setting).pivot(index="year", columns="k", values="return_pct")
          .round(1).to_string())

    # -------------------------------------------------- extreme trades among chosen settings
    print("\n=== largest |gross trade return| among chosen settings (sanity check)")
    ex = []
    for fam, tag in chosen.items():
        t = trades_all[(fam, tag)].stack()
        for (d, s), v in t.abs().sort_values(ascending=False).head(4).items():
            ex.append({"family": fam, "setting": tag, "date": d.date(), "symbol": s,
                       "prev_close": C.shift(1).at[d, s], "open": O.at[d, s], "high": H.at[d, s],
                       "low": L.at[d, s], "close": C.at[d, s], "volume": V.at[d, s],
                       "gap_pct": 100 * gap.at[d, s], "trade_pct": 100 * t.at[(d, s)]})
    print(pd.DataFrame(ex).round(2).to_string(index=False))
    print(f"\nSaved {OUT_SUMMARY}, {OUT_YEARLY}, {OUT_GROWTH}, {OUT_FLAGGED}")


if __name__ == "__main__":
    main()
