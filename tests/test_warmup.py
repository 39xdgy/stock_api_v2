"""Indicators get warm-up history before start_date, but trades start at start_date."""

import types

import numpy as np
import pandas as pd
import pytest

import app.services.market_scanner as ms
from app.services.trading_simulator import TradingSimulator, warmup_start


def prices(start="2023-06-01", periods=300, seed=0):
    rng = np.random.default_rng(seed)
    c = pd.Series(100 + np.cumsum(rng.normal(0, 2, periods)),
                  index=pd.bdate_range(start, periods=periods, tz="America/New_York"))
    return pd.DataFrame({"Open": c, "High": c + 1, "Low": c - 1, "Close": c, "Volume": 1e6})


def test_warmup_start_daily_goes_back_120_days():
    assert warmup_start("2024-04-01", "1d") == "2023-12-03"


@pytest.mark.parametrize("seed", range(5))
def test_no_trade_before_trade_start(seed):
    df = prices(seed=seed)
    trades = TradingSimulator().simulate(df, "kdj", "kdj", 30, 70, trade_start="2024-01-02")["trades"]
    assert trades, "expected some trades on a random walk"
    first = min(pd.Timestamp(t["execution_date"]) for t in trades)
    assert first >= pd.Timestamp("2024-01-02")


def test_signals_use_warmup_bars():
    """With warm-up, results equal running on the full history and discarding
    trading before trade_start, not running on the window alone."""
    df = prices(seed=3)
    sim = TradingSimulator()
    warm = sim.simulate(df, "macd", "macd", trade_start="2024-01-02")
    cold = sim.simulate(df[df.index >= pd.Timestamp("2024-01-02", tz="America/New_York")], "macd", "macd")
    assert warm["trades"] != cold["trades"]


def test_trade_start_after_data_is_an_error():
    assert "error" in TradingSimulator().simulate(prices(), "kdj", "kdj", trade_start="2030-01-01")


def test_scanner_fetches_warmup_history(monkeypatch):
    calls = []

    class FakeTicker:
        def __init__(self, symbol):
            pass

        def history(self, **kw):
            calls.append(kw)
            return prices()

    monkeypatch.setattr(ms, "yf", types.SimpleNamespace(Ticker=FakeTicker))
    monkeypatch.setattr(ms, "time", types.SimpleNamespace(sleep=lambda s: None))
    ms.MarketScanner().scan(buy_indicator="kdj", sell_indicator="kdj", min_trades=0,
                            stock_list=["AAA"], start_date="2024-04-01", end_date="2024-07-01")
    assert calls[0]["start"] == "2023-12-03"
    assert calls[0]["end"] == "2024-07-01"
