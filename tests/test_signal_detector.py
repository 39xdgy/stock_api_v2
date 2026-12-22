"""get_current_signal must agree with the last bar of generate_signals."""

import numpy as np
import pandas as pd
import pytest

from app.services.signal_detector import SignalDetector, SignalType


def make_df(closes):
    c = pd.Series(closes, dtype=float)
    return pd.DataFrame({"Open": c, "High": c + 1, "Low": c - 1, "Close": c, "Volume": 1e6})


def random_walk(seed, n=120):
    return 100 + np.cumsum(np.random.default_rng(seed).normal(0, 1.5, n))


CASES = [
    ("macd", "macd", None, None),
    ("kdj", "kdj", 30, 70),
    ("rsi", "rsi", 30, 70),
    ("kdj", "macd", 30, None),
    ("macd+kdj", "macd+kdj", 30, 70),
    ("macd+rsi", "macd+rsi", 30, 70),
    ("kdj+rsi", "kdj+rsi", 30, 70),
]


@pytest.mark.parametrize("buy,sell,bt,st", CASES)
@pytest.mark.parametrize("seed", range(5))
def test_current_signal_matches_last_bar(buy, sell, bt, st, seed):
    det = SignalDetector()
    df = make_df(random_walk(seed))

    signal, _, values = det.get_current_signal(df, buy, sell, bt, st)
    buys, sells = det.generate_signals(df, buy, sell, bt, st)

    if buys[-1] and sells[-1]:
        expected = SignalType.HOLD
    elif buys[-1]:
        expected = SignalType.BUY
    elif sells[-1]:
        expected = SignalType.SELL
    else:
        expected = SignalType.HOLD
    assert signal == expected
    assert "rsi" in values


def test_rsi_buy_fires_after_a_long_slide():
    det = SignalDetector()
    df = make_df(np.linspace(150, 90, 60))  # steady fall: RSI pinned near 0

    signal, _, values = det.get_current_signal(df, "rsi", "rsi", 30, 70)

    assert signal == SignalType.BUY
    assert values["rsi"] < 30
