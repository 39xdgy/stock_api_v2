"""The services accept every indicator the request schemas accept."""

import types

import numpy as np
import pandas as pd
import pytest

import app.services.market_scanner as ms
from app.core.config import settings
from app.services.signal_detector import is_valid_indicator


@pytest.fixture(autouse=True)
def experimental_on(monkeypatch):
    """These tests cover RSI and combos, which sit behind a feature flag."""
    monkeypatch.setattr(settings, "enable_experimental_indicators", True)


@pytest.mark.parametrize("name", ["macd", "KDJ", "rsi", "macd+kdj", "macd + rsi", "macd+kdj+rsi"])
def test_valid(name):
    assert is_valid_indicator(name)


@pytest.mark.parametrize("name", ["", "boll", "macd+", "macd+boll"])
def test_invalid(name):
    assert not is_valid_indicator(name)


class FakeTicker:
    def __init__(self, symbol):
        rng = np.random.default_rng(len(symbol))
        c = pd.Series(100 + np.cumsum(rng.normal(0, 2, 120)),
                      index=pd.bdate_range("2024-01-01", periods=120))
        self.df = pd.DataFrame({"Open": c, "High": c + 1, "Low": c - 1, "Close": c, "Volume": 1e6})

    def history(self, **_):
        return self.df


@pytest.mark.parametrize("buy,sell", [("rsi", "rsi"), ("macd+kdj", "macd+kdj"), ("kdj", "rsi")])
def test_scanner_runs_rsi_and_confirmation_modes(monkeypatch, buy, sell):
    monkeypatch.setattr(ms, "yf", types.SimpleNamespace(Ticker=FakeTicker))
    monkeypatch.setattr(ms, "time", types.SimpleNamespace(sleep=lambda s: None))

    result = ms.MarketScanner().scan(
        buy_indicator=buy, sell_indicator=sell, buy_threshold=30, sell_threshold=70,
        min_trades=0, stock_list=["AAA", "BBBB"], top_n=2,
        start_date="2024-01-01", end_date="2024-07-01",
    )

    assert "error" not in result, result.get("error")
    assert len(result["top_results"]) == 2


def test_scanner_still_rejects_unknown_indicator(monkeypatch):
    monkeypatch.setattr(ms, "yf", types.SimpleNamespace(Ticker=FakeTicker))
    result = ms.MarketScanner().scan(buy_indicator="boll", sell_indicator="kdj", stock_list=["AAA"])
    assert "Invalid buy indicator" in result["error"]
