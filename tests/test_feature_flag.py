"""RSI and confirmation modes are off unless ENABLE_EXPERIMENTAL_INDICATORS is set."""

import pytest
from fastapi.testclient import TestClient

import app.services.market_scanner as ms
from app.core.config import Settings, settings
from app.main import app
from app.services.signal_detector import indicator_error


@pytest.fixture(autouse=True)
def flag_off(monkeypatch):
    monkeypatch.setattr(settings, "enable_experimental_indicators", False)


def test_flag_defaults_off(monkeypatch):
    monkeypatch.delenv("ENABLE_EXPERIMENTAL_INDICATORS", raising=False)
    assert Settings(_env_file=None).enable_experimental_indicators is False


def test_flag_reads_environment(monkeypatch):
    monkeypatch.setenv("ENABLE_EXPERIMENTAL_INDICATORS", "true")
    assert Settings(_env_file=None).enable_experimental_indicators is True


@pytest.mark.parametrize("name", ["macd", "KDJ"])
def test_macd_and_kdj_stay_on(name):
    assert indicator_error(name) is None


@pytest.mark.parametrize("name", ["rsi", "macd+kdj", "kdj+rsi"])
def test_rsi_and_combos_are_off(name):
    assert "ENABLE_EXPERIMENTAL_INDICATORS" in indicator_error(name)


def test_unknown_indicator_is_reported_as_unknown():
    assert indicator_error("boll").startswith("Unknown indicator 'boll'")


def test_scanner_refuses_rsi_with_reason():
    result = ms.MarketScanner().scan(buy_indicator="rsi", sell_indicator="kdj", stock_list=["AAA"])
    assert "turned off" in result["error"]


@pytest.mark.parametrize("path,body", [
    ("/api/v1/market_scanner/scan", {"buy_indicator": "rsi", "sell_indicator": "kdj"}),
    ("/api/v1/trading_signals/current", {"stocks": ["AAPL"], "buy_indicator": "macd+kdj", "sell_indicator": "kdj"}),
])
def test_api_returns_422_with_reason(path, body):
    r = TestClient(app).post(path, json=body)
    assert r.status_code == 422, r.text
    assert "ENABLE_EXPERIMENTAL_INDICATORS" in r.text
