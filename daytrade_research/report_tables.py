"""Small tables for the day-trading report, built from the three studies.

    python3 daytrade_research/report_tables.py

Reads daytrade_daily_*.csv and daytrade_intraday_*.csv from this folder and
intraday_monitor/backtest/summary.csv (the replay of the live strategies), and
writes report_*.csv next to this file.
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPLAY = os.path.join(HERE, "..", "..", "intraday_monitor", "backtest", "summary.csv")


def daily():
    s = pd.read_csv(os.path.join(HERE, "daytrade_daily_summary.csv"))
    oos = s[s["sample"] == "out_of_sample"]
    rows = []
    picks = [
        ("spy_bh", "SPY 买入持有", (oos.strategy == "SPY_buy_hold")),
        ("spy_oc", "SPY 只拿日内（开盘买、收盘卖）", (oos.strategy == "SPY_open_to_close")),
        ("spy_on", "SPY 只拿隔夜（收盘买、开盘卖）", (oos.strategy == "SPY_overnight")),
        ("gap_fade", "做空高开股（高开 ≥2% 且 ≥ATR）", (oos.strategy == "gap_fade") & (oos.chosen_in_sample == True)),
        ("gap_go", "追高开股（高开 ≥6%）", (oos.strategy == "gap_go") & (oos.chosen_in_sample == True)),
        ("gapdown_buy", "抄低开股（低开 ≥2%）", (oos.strategy == "gapdown_buy") & (oos.chosen_in_sample == True)),
        ("reversal", "做空昨天涨最多的 5 只", (oos.strategy == "reversal") & (oos.chosen_in_sample == True)),
    ]
    for key, label, m in picks:
        part = oos[m]
        by = {int(c): r for c, r in part.set_index("cost_bps").iterrows()}
        r0 = by[0]
        r10 = by.get(10, r0)
        r20 = by.get(20, r0)
        rows.append({
            "key": key, "label": label,
            "trades_per_year": round(float(r0.trades_per_year)),
            "gross_cagr": round(float(r0.cagr_pct), 1),
            "net10_cagr": round(float(r10.cagr_pct), 1),
            "net20_cagr": round(float(r20.cagr_pct), 1),
            "net10_sharpe": round(float(r10.sharpe), 2),
            "net10_maxdd": round(float(r10.max_dd_pct), 1),
        })
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(HERE, "report_daily.csv"), index=False)

    g = pd.read_csv(os.path.join(HERE, "daytrade_daily_growth.csv"), parse_dates=["date"])
    keep = {"SPY_buy_hold": "spy_bh", "SPY_open_to_close": "spy_oc", "SPY_overnight": "spy_on",
            "gap_fade_gap2_atr_net10": "gap_fade"}
    g = g[g.series.isin(keep)].copy()
    g["series"] = g.series.map(keep)
    g["week"] = g.date.dt.to_period("W")
    g = g.sort_values("date").groupby(["series", "week"], as_index=False).last()
    g["date"] = g.date.dt.strftime("%Y-%m-%d")
    g["growth"] = g.growth.round(4)
    g[["date", "series", "growth"]].sort_values(["date", "series"]).to_csv(
        os.path.join(HERE, "report_growth.csv"), index=False)


def intraday():
    s = pd.read_csv(os.path.join(HERE, "daytrade_intraday_summary.csv"))
    picks = [
        ("momentum_1h", "日内动量（开盘方向 → 最后半小时）", "intraday_momentum_1h", "own_sign"),
        ("oc_1h", "每天开盘买、收盘卖（对照）", "baseline_open_to_close_1h", "long_open_to_close"),
        ("orb5", "开盘区间突破，5 分钟", "orb", "OR5_close"),
        ("orb15", "开盘区间突破，15 分钟", "orb", "OR15_close"),
        ("orb30", "开盘区间突破，30 分钟", "orb", "OR30_close"),
        ("orb30_play", "30 分钟突破，只做放量股", "orb_in_play", "OR30_close"),
        ("vwap", "VWAP 上穿做多、下穿做空", "vwap_trend", "long_short_flip"),
        ("macd5", "5 分钟 MACD 金叉死叉", "macd_5m", "cross_long_short"),
        ("kdj5", "5 分钟 KDJ 30/70，只做多", "kdj_5m", "30_70_long_only"),
    ]
    rows = []
    for key, label, strat, variant in picks:
        part = s[(s.strategy == strat) & (s.variant == variant)]
        real = part[part.realistic == True].set_index("group")
        gross = part[part.cost_bps_per_side.astype(str) == "0"].set_index("group")
        row = {"key": key, "label": label, "data": part.data.iloc[0], "days": int(part.n_days.iloc[0])}
        for grp in ("etf", "large", "volatile"):
            row[f"{grp}_gross"] = round(float(gross.loc[grp, "avg_net_bps"]), 1) if grp in gross.index else None
            row[f"{grp}_net"] = round(float(real.loc[grp, "avg_net_bps"]), 1) if grp in real.index else None
        row["all_t"] = round(float(real.loc["all", "t_clustered"]), 2)
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "report_intraday.csv"), index=False)


def replay():
    s = pd.read_csv(REPLAY)
    picks = [
        ("om_default", "开盘冲刺（默认设置）", "open_move[default,per_symbol]"),
        ("om_gateoff", "开盘冲刺（去掉盘前成交量门槛）", "open_move[pm_gate_off,per_symbol]"),
        ("cf_ls", "指标共振，多空都做", "intraday_confluence[long_short]"),
        ("cf_long", "指标共振，只做多", "intraday_confluence[long_only]"),
    ]
    rows = []
    for key, label, strat in picks:
        part = s[(s.strategy == strat) & (s.universe == "all")].set_index("cost_bps")
        r5 = part.loc[5]
        rows.append({
            "key": key, "label": label, "trades": int(r5.trades),
            "gross_pct": round(100 * float(part.loc[0, "avg_gross_per_trade"]), 2),
            "net5_pct": round(100 * float(r5.avg_net_per_trade), 2),
            "net10_pct": round(100 * float(part.loc[10, "avg_net_per_trade"]), 2),
            "hit_rate_pct": round(100 * float(r5.hit_rate), 1),
            "t5": round(float(r5.t_stat_day_clustered), 2),
            "book_net5_pct": round(100 * float(r5.book_compounded), 1),
            "hold_pct": round(100 * float(r5.bh_window_ew), 1),
            "symbol_days": int(r5.symbol_days),
        })
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "report_replay.csv"), index=False)


if __name__ == "__main__":
    daily()
    intraday()
    replay()
    for f in sorted(os.listdir(HERE)):
        if f.startswith("report_") and f.endswith(".csv"):
            print(f, len(pd.read_csv(os.path.join(HERE, f))), "rows")
