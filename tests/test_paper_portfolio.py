"""paper_portfolio.py on fake prices: no network."""

import types
from datetime import date

import numpy as np
import pandas as pd
import pytest

import app.services.market_scanner as ms
import paper_portfolio as pp

SYMBOLS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH", "III", "JJJ", "KKK", "LLL", "SPY"]
UNIVERSE = SYMBOLS[:-1]
INDEX = pd.bdate_range("2025-01-01", "2027-06-30", tz="America/New_York")


def series(symbol):
    rng = np.random.default_rng(sum(map(ord, symbol)))
    vol = 0.01 + 0.002 * (sum(map(ord, symbol)) % 7)  # different volatilities
    c = 100 * np.exp(np.cumsum(rng.normal(0.0005, vol, len(INDEX))))
    return pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": 1e6}, index=INDEX)


DATA = {s: series(s) for s in SYMBOLS}


class FakeTicker:
    def __init__(self, symbol):
        self.df = DATA.get(symbol, DATA["AAA"].iloc[0:0])

    def history(self, start=None, end=None, **_):
        idx = self.df.index.tz_localize(None)
        return self.df[(idx >= pd.Timestamp(start)) & (idx < pd.Timestamp(end))]


@pytest.fixture(autouse=True)
def fake_world(monkeypatch, tmp_path):
    fake = types.SimpleNamespace(Ticker=FakeTicker)
    monkeypatch.setattr(pp, "yf", fake)
    monkeypatch.setattr(ms, "yf", fake)
    monkeypatch.setattr(ms, "time", types.SimpleNamespace(sleep=lambda s: None, time=lambda: 0))
    monkeypatch.setattr(pp, "POSITIONS_CSV", str(tmp_path / "positions.csv"))
    monkeypatch.setattr(pp, "SUMMARY_CSV", str(tmp_path / "summary.csv"))
    monkeypatch.setattr(pp, "universe_on", lambda day: UNIVERSE)
    monkeypatch.setattr(pp, "PRICE_CACHE", str(tmp_path / "paper_prices.pkl"))
    monkeypatch.setattr(pp, "SEED_CACHE", str(tmp_path / "seed.pkl"))
    # Let every fake stock qualify: no minimum trade count.
    monkeypatch.setitem(pp.SELECTION, "min_trades", 0)


def close_price(sym, on):
    c = DATA[sym]["Close"].copy()
    c.index = c.index.tz_localize(None)
    return c.loc[:on].iloc[-1]


def test_quarter_helpers():
    assert pp.quarter_of(date(2026, 12, 22)) == "2026Q4"
    assert pp.quarter_bounds("2026Q4") == (date(2026, 10, 1), date(2026, 12, 31))
    assert pp.quarter_bounds("2027Q1") == (date(2027, 1, 1), date(2027, 3, 31))
    assert pp.previous_quarter("2027Q1") == "2026Q4"
    assert pp.next_quarter("2026Q4") == "2027Q1"


def test_default_strategies_come_from_round2():
    assert pp.strategy_spec("kdj_35_65")["buy_threshold"] == 35
    assert pp.strategy_spec("kdj_35_65")["sell_threshold"] == 65
    with pytest.raises(ValueError):
        pp.strategy_spec("nope")


def test_open_records_each_strategy_baseline_and_spy_once():
    opened = pp.open_quarter(date(2027, 1, 4), universe=UNIVERSE)
    assert opened == ["kdj_30_70", "kdj_35_65", pp.BASELINE]
    book = pd.read_csv(pp.POSITIONS_CSV)
    assert set(book.strategy) == {"kdj_30_70", "kdj_35_65", pp.BASELINE, "SPY"}
    assert (book.quarter == "2027Q1").all()
    assert ((book.strategy == "SPY") & (book.role == "spy")).sum() == 1
    assert (book[book.strategy == pp.BASELINE].role == "pick").sum() == 10
    assert pp.open_quarter(date(2027, 1, 5), universe=UNIVERSE) == []
    assert len(pd.read_csv(pp.POSITIONS_CSV)) == len(book)


def test_open_adds_a_new_strategy_to_an_open_quarter():
    pp.open_quarter(date(2027, 1, 4), ["kdj_30_70"], universe=UNIVERSE)
    assert pp.open_quarter(date(2027, 1, 5), ["kdj_30_70", "kdj_35_65"], universe=UNIVERSE) == ["kdj_35_65"]
    book = pd.read_csv(pp.POSITIONS_CSV)
    assert (book.strategy == "SPY").sum() == 1


def test_volatility_baseline_picks_the_most_volatile():
    picks = pp.select_volatile("2027Q1", UNIVERSE, n=3)
    vols = {}
    for s in UNIVERSE:
        c = DATA[s]["Close"]
        c.index = c.index.tz_localize(None)
        vols[s] = np.log(c.loc["2026-10-01":"2026-12-31"]).diff().std()
    assert picks == sorted(sorted(vols, key=vols.get, reverse=True)[:3])


def test_open_refuses_a_quarter_already_under_way():
    """On 2026-12-22, 2026Q4 is 82 days old and 2027Q1 hasn't started."""
    assert pp.open_quarter(date(2026, 12, 22), universe=UNIVERSE) == []
    assert pp.open_quarter(date(2026, 12, 22), ["kdj_30_70"], universe=UNIVERSE, allow_late=True) != []


def test_open_on_a_weekend_prices_at_the_last_close():
    pp.open_quarter(date(2027, 1, 2), ["kdj_30_70"], universe=UNIVERSE)  # a Saturday
    book = pd.read_csv(pp.POSITIONS_CSV)
    # The fake calendar has no holidays, so Friday 2027-01-01 is the last bar.
    assert (book.price_date == "2027-01-01").all()
    assert (book.opened_on == "2027-01-02").all()


def test_close_computes_returns_against_spy():
    pp.open_quarter(date(2027, 1, 4), universe=UNIVERSE)
    assert pp.close_quarters(date(2027, 3, 31)) == []  # not over yet
    closed = pp.close_quarters(date(2027, 4, 2))
    assert sorted(closed) == sorted(("2027Q1", k) for k in ["kdj_30_70", "kdj_35_65", pp.BASELINE])
    summary = pd.read_csv(pp.SUMMARY_CSV)
    book = pd.read_csv(pp.POSITIONS_CSV)

    def ret(sym, c):
        return ((1 - c) ** 2 * close_price(sym, "2027-03-31") / close_price(sym, "2027-01-04") - 1) * 100

    for _, s in summary.iterrows():
        picks = book[(book.strategy == s.strategy) & (book.role == "pick")].symbol
        assert s.picks_return == pytest.approx(np.mean([ret(p, 0.001) for p in picks]), abs=0.01)
        assert s.spy_return == pytest.approx(ret("SPY", 0), abs=0.01)
        assert s.picks_vs_spy == pytest.approx(s.picks_return - s.spy_return, abs=0.02)
    assert summary.set_index("strategy").strategy_return.drop(pp.BASELINE).notna().all()
    assert np.isnan(summary.set_index("strategy").strategy_return[pp.BASELINE])
    assert pp.close_quarters(date(2027, 4, 3)) == []  # closes once


def test_backfill_replays_quarters_and_leaves_current_open():
    pp.backfill("2026Q1", date(2026, 12, 22), cached=False)
    book = pd.read_csv(pp.POSITIONS_CSV)
    summary = pd.read_csv(pp.SUMMARY_CSV)
    assert sorted(book.quarter.unique()) == ["2026Q1", "2026Q2", "2026Q3", "2026Q4"]
    assert sorted(summary.quarter.unique()) == ["2026Q1", "2026Q2", "2026Q3"]
    assert len(summary) == 3 * 3  # two strategies and the baseline per quarter
    assert book.backfilled.all() and summary.backfilled.all()
    assert (book[book.quarter == "2026Q2"].opened_on == "2026-04-02").all()
    pp.backfill("2026Q1", date(2026, 12, 22), cached=False)  # idempotent
    assert len(pd.read_csv(pp.POSITIONS_CSV)) == len(book)
    assert len(pd.read_csv(pp.SUMMARY_CSV)) == len(summary)


def test_status_prints_open_and_closed(capsys):
    pp.backfill("2026Q3", date(2026, 12, 22), cached=False)
    pp.status(date(2026, 12, 22))
    out = capsys.readouterr().out
    assert "Open: 2026Q4" in out and "Closed quarters" in out and "Compounded" in out
    assert pp.BASELINE in out


def test_backfill_from_seeded_cache_makes_no_requests(monkeypatch):
    import pickle

    seed = {}
    for sym, df in DATA.items():
        d = df.copy()
        d.index = d.index.tz_localize(None)
        seed[sym] = d[d.index <= "2026-12-31"]
    with open(pp.SEED_CACHE, "wb") as f:
        pickle.dump(seed, f)

    def no_network(*a, **k):
        raise AssertionError("backfill should not download when the cache is fresh")

    monkeypatch.setattr(pp, "download", no_network)
    pp.backfill("2026Q2", date(2026, 12, 22))
    summary = pd.read_csv(pp.SUMMARY_CSV)
    assert sorted(summary.quarter.unique()) == ["2026Q2", "2026Q3"]
    with open(pp.PRICE_CACHE, "rb") as f:
        assert set(pickle.load(f)) == set(SYMBOLS)
