"""
Is holding the stocks a strategy selects better than holding any stocks
from the same universe?

backtest_round2 found that buying the 10 stocks a strategy selects and
holding them for the next quarter beats SPY by a wide margin. The universe,
though, is today's large caps (stocks_by_market_cap.json, 2025-07), so it
holds only stocks that went on to become large. This script separates the
two effects, using the prices backtest_round2.py cached:

- universe: equal-weight hold of every stock in the universe
- random 10: the distribution of 10 stocks drawn at random from it
- momentum 10: the 10 best performers of the selection quarter
- each strategy's selected stocks, from backtest_round2_periods.csv

Run backtest_round2.py first. Writes selection_vs_universe.csv.
"""

import numpy as np
import pandas as pd

import backtest_round2 as bt

RANDOM_DRAWS = 5000
STRATEGIES = ["kdj_30_70", "kdj_30_70_spy200", "kdj30_buy_macd_sell", "kdj_35_65", "macd", "rsi_30_70"]
OUT = "selection_vs_universe.csv"


def quarter_return(df, start, end, commission):
    w = bt.window(df, start, end)
    if len(w) < 2:
        return np.nan
    return ((1 - commission) ** 2 * w["Close"].iloc[-1] / w["Open"].iloc[0] - 1) * 100


def main():
    from app.core.config import settings

    prices = bt.load_prices(refresh=False)
    bt.PRICES = prices
    c = settings.commission_rate
    universe = [s for s in prices if s != "SPY"]
    periods = pd.read_csv(bt.PERIODS_CSV)
    rng = np.random.default_rng(0)

    rows = []
    for p in bt.generate_periods():
        q = bt.trading_quarter(p["label"])
        # Only stocks that traded through both quarters: a stock must have
        # existed in the selection quarter to be selectable.
        sel = {s: quarter_return(prices[s], p["selection_start"], p["selection_end"], 0) for s in universe}
        trd = {s: quarter_return(prices[s], p["trading_start"], p["trading_end"], c) for s in universe}
        ok = [s for s in universe if np.isfinite(sel[s]) and np.isfinite(trd[s])]
        r = np.array([trd[s] for s in ok])

        draws = np.array([r[rng.choice(len(r), 10, replace=False)].mean() for _ in range(RANDOM_DRAWS)])
        momentum = sorted(ok, key=lambda s: sel[s], reverse=True)[:10]
        row = {
            "trading_quarter": q,
            "universe_size": len(ok),
            "spy": quarter_return(prices["SPY"], p["trading_start"], p["trading_end"], 0),
            "universe_hold": r.mean(),
            "random10_median": np.median(draws),
            "momentum10_hold": np.mean([trd[s] for s in momentum]),
        }
        for k in STRATEGIES:
            hit = periods[(periods.key == k) & (periods.period == p["label"])]
            v = hit["same_stock_hold"].iloc[0] if len(hit) else np.nan
            row[f"{k}_hold"] = v
            row[f"{k}_pctile_vs_random"] = (draws < v).mean() * 100 if np.isfinite(v) else np.nan
        rows.append(row)

    df = pd.DataFrame(rows).round(2)
    df.to_csv(OUT, index=False)

    for tag, part in (("2022-2025", df[~df.trading_quarter.str.startswith("2026")]),
                      ("2026", df[df.trading_quarter.str.startswith("2026")])):
        print(f"\n== {tag}: {len(part)} quarters, average per quarter")
        cols = ["spy", "universe_hold", "random10_median", "momentum10_hold"] + [f"{k}_hold" for k in STRATEGIES]
        means = part[cols].mean()
        for col in cols:
            extra = ""
            if col.endswith("_hold") and col not in ("universe_hold", "momentum10_hold"):
                k = col[:-5]
                vs = (part[col] - part["universe_hold"]).dropna()
                t = vs.mean() / (vs.std(ddof=1) / np.sqrt(len(vs))) if len(vs) > 1 and vs.std() > 0 else np.nan
                extra = (f"  vs universe {vs.mean():+6.2f} (t {t:+.2f}, beat {int((vs > 0).sum())}/{len(vs)})"
                         f"  median percentile vs random 10: {part[f'{k}_pctile_vs_random'].median():.0f}")
            print(f"  {col:32s} {means[col]:7.2f}{extra}")
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
