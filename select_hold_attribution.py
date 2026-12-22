"""
Is "select 10 stocks by a prior-quarter strategy backtest, then hold them
for the next quarter" real alpha, or just high beta / volatility in a rising
market?

Uses only data already produced by backtest_sp500_pit.py:
- .backtest_cache/sp500_prices.pkl (daily prices, read only)
- backtest_sp500_pit_periods.csv (each strategy's picks per quarter)
- sp500_constituents.csv / sp500_changes.csv (point-in-time membership)

Every basket is equal-weight, bought at the trading quarter's first open and
sold at its last close, 0.1% commission each way. Baselines are chosen from
the same point-in-time universe using only selection-quarter data.

Outputs:
- select_hold_attribution_quarterly.csv   next-quarter hold return per basket
- select_hold_attribution_capm.csv        daily CAPM alpha/beta (Newey-West t)
- select_hold_attribution_summary.csv     averages, beta-neutral excess, risk, bootstrap CIs
- select_hold_attribution_overlap.csv     picks shared with the vol/beta baskets
"""

import pickle

import numpy as np
import pandas as pd

import backtest_round2 as bt
import backtest_sp500_pit as pit

STRATS = ["kdj_30_70", "kdj30_buy_macd_sell", "kdj_35_65", "macd"]
COMMISSION = 0.001
RANDOM_DRAWS = 2000
BOOT = 10_000
NW_LAGS = 5
SEED = 0


def load():
    with open(pit.PRICES_CACHE, "rb") as f:
        prices = pickle.load(f)
    current = {pit.yahoo(t) for t in pd.read_csv(pit.CONSTITUENTS_CSV)["ticker"]}
    changes = pd.read_csv(pit.CHANGES_CSV, parse_dates=["date"])
    picks = pd.read_csv(pit.OUT_PERIODS)
    return prices, current, changes, picks


def ols_nw(y, x, lags=NW_LAGS):
    """OLS y = a + b x with Newey-West standard errors. Returns a, b, t_a, t_b, r2."""
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    n = len(y)
    xtx_inv = np.linalg.inv(X.T @ X)
    u = X * e[:, None]
    S = u.T @ u
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        g = u[L:].T @ u[:-L]
        S += w * (g + g.T)
    cov = xtx_inv @ S @ xtx_inv
    se = np.sqrt(np.diag(cov))
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return beta[0], beta[1], beta[0] / se[0], beta[1] / se[1], r2


def max_drawdown(growth):
    peak = np.maximum.accumulate(growth)
    return float((growth / peak - 1).min() * 100)


def run():
    prices, current, changes, picks = load()
    periods = bt.generate_periods()
    spy = prices["SPY"]
    spy_ret = spy["Close"].pct_change()
    spy_ret.index = spy_ret.index.normalize()
    spy_sma200 = spy["Close"].rolling(200).mean()
    rng = np.random.default_rng(SEED)

    recs, daily_parts, overlap_rows = [], {}, []
    baskets_names = ["top_vol", "top_beta", "momentum", "reversal"] + STRATS

    for p in periods:
        label, q = p["label"], bt.trading_quarter(p["label"])
        members = pit.members_on(p["selection_start"], current, changes)
        universe = sorted(s for s in members
                          if pit.has_data(prices.get(s, bt.EMPTY), p["selection_start"], p["selection_end"]))

        sel_spy = bt.window(spy, p["selection_start"], p["selection_end"])["Close"].pct_change().dropna()
        stats = {}
        for s in universe:
            w = bt.window(prices[s], p["selection_start"], p["selection_end"])
            r = w["Close"].pct_change().dropna()
            if len(r) < 20:
                continue
            j = pd.concat([r, sel_spy], axis=1, keys=["s", "m"]).dropna()
            if len(j) < 20:
                continue
            stats[s] = {"ret": w["Close"].iloc[-1] / w["Close"].iloc[0] - 1,
                        "vol": r.std() * np.sqrt(252),
                        "beta": np.cov(j.s, j.m)[0, 1] / j.m.var()}
        st = pd.DataFrame(stats).T

        def window_t(s):
            return bt.window(prices.get(s, bt.EMPTY), p["trading_start"], p["trading_end"])

        def hold(s):
            w = window_t(s)
            if len(w) < 2:
                return np.nan
            return ((1 - COMMISSION) ** 2 * w["Close"].iloc[-1] / w["Open"].iloc[0] - 1) * 100

        trd = pd.Series({s: hold(s) for s in st.index}).dropna()
        st = st.loc[trd.index]

        baskets = {
            "top_vol": list(st.sort_values("vol", ascending=False).index[:10]),
            "top_beta": list(st.sort_values("beta", ascending=False).index[:10]),
            "momentum": list(st.sort_values("ret", ascending=False).index[:10]),
            "reversal": list(st.sort_values("ret").index[:10]),
        }
        for k in STRATS:
            row = picks[(picks.key == k) & (picks.period == label)]
            stocks = row.stocks.iloc[0] if len(row) and isinstance(row.stocks.iloc[0], str) else ""
            baskets[k] = stocks.split()

        sw = bt.window(spy, p["trading_start"], p["trading_end"])
        sel_last = spy.loc[:p["selection_end"]].index[-1]
        rec = {"trading_quarter": q, "period": label, "universe_size": len(trd),
               "spy": (sw["Close"].iloc[-1] / sw["Open"].iloc[0] - 1) * 100,
               "universe": trd.mean(),
               "random10_median": float(np.median([trd.values[rng.choice(len(trd), 10, replace=False)].mean()
                                                   for _ in range(RANDOM_DRAWS)])),
               "spy_above_200": bool(spy.loc[sel_last, "Close"] > spy_sma200.loc[sel_last])}

        for name in baskets_names:
            stocks = baskets[name]
            rs = [hold(s) for s in stocks]
            rs = [v for v in rs if np.isfinite(v)]
            rec[name] = float(np.mean(rs)) if rs else np.nan
            known = [s for s in stocks if s in st.index]
            rec[f"{name}_beta_sel"] = float(st.loc[known, "beta"].mean()) if known else np.nan
            rec[f"{name}_vol_sel"] = float(st.loc[known, "vol"].mean()) if known else np.nan
            paths = []
            for s in stocks:
                w = window_t(s)
                if len(w) >= 2:
                    # Value path: entry at first open, then daily closes, so the
                    # compounded daily series equals the quarterly hold (pre-commission).
                    v = w["Close"] / w["Open"].iloc[0]
                    paths.append(v)
            if paths:
                val = pd.concat(paths, axis=1).ffill().mean(axis=1)
                dr = pd.concat([pd.Series([val.iloc[0] - 1], index=[val.index[0]]), val.pct_change().iloc[1:]])
                dr.index = pd.DatetimeIndex(dr.index).normalize()
                daily_parts.setdefault(name, []).append(dr)
            else:
                # Cash quarter: zero daily returns on SPY's trading days.
                idx = pd.DatetimeIndex(sw.index).normalize()
                daily_parts.setdefault(name, []).append(pd.Series(0.0, index=idx))

        # Matched baselines: for each pick, the 5 non-picks closest in
        # selection-quarter vol (or beta); equal-weight their next-quarter holds.
        for k in STRATS:
            known = [s for s in baskets[k] if s in st.index]
            others = st.drop(index=known)
            for col in ("vol", "beta"):
                nb = set()
                for s in known:
                    nb |= set((others[col] - st.loc[s, col]).abs().nsmallest(5).index)
                rec[f"{k}_{col}_matched"] = float(trd.loc[list(nb)].mean()) if nb else np.nan

        for k in STRATS:
            ps = set(baskets[k])
            if not ps:
                continue
            overlap_rows.append({"trading_quarter": q, "strategy": k, "n_picks": len(ps),
                                 "in_top_vol": len(ps & set(baskets["top_vol"])),
                                 "in_top_beta": len(ps & set(baskets["top_beta"])),
                                 "in_momentum": len(ps & set(baskets["momentum"])),
                                 "pick_vol_pctile": float(st.vol.rank(pct=True).reindex(list(ps)).mean() * 100),
                                 "pick_beta_pctile": float(st.beta.rank(pct=True).reindex(list(ps)).mean() * 100)})
        recs.append(rec)

    q = pd.DataFrame(recs)

    # Vol-matched baseline: per quarter, the 10 universe stocks closest in
    # selection-quarter vol to each pick set's average is approximated by a
    # vol-decile basket; simpler and transparent: use top_vol as the high-vol
    # proxy and also report per-quarter beta-neutral excess.
    q.round(3).to_csv("select_hold_attribution_quarterly.csv", index=False)

    # ---------------- CAPM on stitched daily series
    capm = []
    for name in baskets_names + ["universe_proxy"]:
        if name == "universe_proxy":
            continue
        d = pd.concat(daily_parts[name]).sort_index()
        d = d[~d.index.duplicated()]
        m = spy_ret.reindex(d.index)
        ok = m.notna() & d.notna()
        y, x = d[ok].values, m[ok].values
        a, b, ta, tb, r2 = ols_nw(y, x)
        capm.append({"basket": name, "days": int(ok.sum()), "alpha_ann_pct": a * 252 * 100,
                     "alpha_t_nw": ta, "beta": b, "r2": r2,
                     "ann_return_pct": ((1 + d[ok]).prod() ** (252 / ok.sum()) - 1) * 100,
                     "ann_vol_pct": d[ok].std() * np.sqrt(252) * 100})
    spy_days = spy_ret.reindex(pd.concat(daily_parts["top_vol"]).sort_index().index.unique()).dropna()
    capm.append({"basket": "SPY", "days": len(spy_days), "alpha_ann_pct": 0.0, "alpha_t_nw": np.nan,
                 "beta": 1.0, "r2": 1.0,
                 "ann_return_pct": ((1 + spy_days).prod() ** (252 / len(spy_days)) - 1) * 100,
                 "ann_vol_pct": spy_days.std() * np.sqrt(252) * 100})
    capm = pd.DataFrame(capm)
    capm.round(3).to_csv("select_hold_attribution_capm.csv", index=False)
    beta_of = capm.set_index("basket")["beta"]

    # ---------------- summary per basket
    rows = []
    rng = np.random.default_rng(SEED + 1)
    for tag, part in (("2022Q2-2026Q3", q), ("2022Q2-2025Q4", q[q.period < bt.HOLDOUT_FROM]),
                      ("2026Q1-Q3", q[q.period >= bt.HOLDOUT_FROM])):
        for name in ["spy", "universe", "random10_median"] + baskets_names:
            r = part[name] / 100
            g = np.cumprod(1 + r.values)
            row = {"window": tag, "basket": name, "quarters": len(part),
                   "avg_q_pct": r.mean() * 100, "median_q_pct": r.median() * 100,
                   "worst_q_pct": r.min() * 100, "beat_spy": int((part[name] > part.spy).sum()),
                   "growth_x": g[-1], "max_dd_q_pct": max_drawdown(np.r_[1, g])}
            if name in baskets_names:
                b = beta_of[name]
                bn = part[name] - b * part.spy
                row["daily_beta"] = b
                row["beta_neutral_avg_q_pct"] = bn.mean()
                row["avg_sel_beta"] = part[f"{name}_beta_sel"].mean()
                row["avg_sel_vol"] = part[f"{name}_vol_sel"].mean()
                bases = ["top_vol", "top_beta", "universe"]
                if name in STRATS:
                    bases += [f"{name}_vol_matched", f"{name}_beta_matched"]
                for base in bases:
                    if name == base:
                        continue
                    ex = (part[name] - part[base]).dropna().values
                    base = base.replace(f"{name}_", "")
                    if len(ex) > 1:
                        boot = rng.choice(ex, size=(BOOT, len(ex)), replace=True).mean(axis=1)
                        row[f"vs_{base}_avg"] = ex.mean()
                        row[f"vs_{base}_ci95"] = f"[{np.percentile(boot, 2.5):.2f}, {np.percentile(boot, 97.5):.2f}]"
                        row[f"vs_{base}_beat"] = f"{int((ex > 0).sum())}/{len(ex)}"
            rows.append(row)

        # SPY-200 variants for each strategy's picks.
        for name in STRATS:
            for alt in ("spy", "cash"):
                fallback = part.spy if alt == "spy" else 0.0
                r = np.where(part.spy_above_200, part[name], fallback) / 100
                g = np.cumprod(1 + r)
                rows.append({"window": tag, "basket": f"{name}_spy200_else_{alt}", "quarters": len(part),
                             "avg_q_pct": r.mean() * 100, "median_q_pct": np.median(r) * 100,
                             "worst_q_pct": r.min() * 100,
                             "beat_spy": int((r * 100 > part.spy.values).sum()),
                             "growth_x": g[-1], "max_dd_q_pct": max_drawdown(np.r_[1, g])})

    summary = pd.DataFrame(rows)
    summary.round(3).to_csv("select_hold_attribution_summary.csv", index=False)

    ov = pd.DataFrame(overlap_rows)
    ov.round(2).to_csv("select_hold_attribution_overlap.csv", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(capm.round(2).to_string(index=False))
    full = summary[summary.window == "2022Q2-2026Q3"]
    print(full[["basket", "avg_q_pct", "median_q_pct", "worst_q_pct", "beat_spy", "growth_x", "max_dd_q_pct",
                "daily_beta", "beta_neutral_avg_q_pct", "avg_sel_beta", "avg_sel_vol",
                "vs_universe_avg", "vs_universe_ci95"]].round(2).to_string(index=False))
    print(full[full.basket.isin(STRATS)][["basket", "vs_vol_matched_avg", "vs_vol_matched_ci95", "vs_vol_matched_beat",
                                          "vs_beta_matched_avg", "vs_beta_matched_ci95", "vs_beta_matched_beat",
                                          "vs_top_vol_avg", "vs_top_vol_ci95"]].round(2).to_string(index=False))
    pre = summary[(summary.window == "2022Q2-2025Q4") & summary.basket.isin(STRATS)]
    print("2022-2025 only:")
    print(pre[["basket", "avg_q_pct", "vs_vol_matched_avg", "vs_vol_matched_ci95", "vs_universe_avg"]].round(2).to_string(index=False))
    post = summary[(summary.window == "2026Q1-Q3") & summary.basket.isin(STRATS + ["spy", "universe"])]
    print("2026 holdout:")
    print(post[["basket", "avg_q_pct", "vs_vol_matched_avg", "vs_universe_avg"]].round(2).to_string(index=False))
    print(ov.groupby("strategy")[["n_picks", "in_top_vol", "in_top_beta", "in_momentum",
                                  "pick_vol_pctile", "pick_beta_pctile"]].mean().round(2))
    print("SPY above 200-day at selection end:", int(q.spy_above_200.sum()), "/", len(q))


if __name__ == "__main__":
    run()
