# Paper portfolio

`paper_portfolio.py` keeps a forward, paper-only record of the selections the
backtests left standing. No broker, no real money.

Each quarter, for each tracked strategy (default `kdj_30_70` and `kdj_35_65`
from `backtest_round2.STRATEGIES`), it selects up to 10 stocks from the S&P 500
by running the strategy backtest on the quarter that just ended (same request
as `backtest_round2.py`), "buys" them equal-weight at the latest close and holds
them to the end of the quarter. Each strategy is compared with:

- SPY over the same days;
- trading the same picks by the strategy's own rules (`strategy_return`);
- `top10_volatility`: the 10 most volatile stocks in the same universe over the
  selection quarter. If the picks can't beat this, the selection adds nothing
  beyond taking more risk.

| File | What's in it |
|---|---|
| `paper_portfolio.csv` | One row per position: quarter, strategy, opened_on, price_date, symbol, role (`pick`, `spy`, or `cash` when nothing qualified), open_price, backfilled |
| `paper_portfolio_summary.csv` | One row per closed quarter and strategy: picks, SPY and strategy returns |

```bash
python3 paper_portfolio.py status                 # open positions, record so far
python3 paper_portfolio.py close                  # close quarters that have ended
python3 paper_portfolio.py open                   # open the current quarter
python3 paper_portfolio.py --as-of 2027-01-04 open
python3 paper_portfolio.py --strategies kdj_30_70 open
python3 paper_portfolio.py backfill --from 2026Q1 # replay past quarters on time
```

`open` refuses a quarter more than 10 days old (picks recorded late would have
seen part of the quarter they predict) unless `--allow-late`, and never opens
a strategy twice in a quarter. Returns use split- and dividend-adjusted prices
fetched at close, from the close on `price_date` to the quarter's last close;
picks pay 0.1% commission each way.

Rows marked `backfilled` were replayed after the fact on the S&P 500 as it
stood at the time (`sp500_changes.csv`); everything else was recorded on the
day.

The schedule is `deploy/com.stocks.paper-portfolio.plist`: `close` then `open`
at 18:00 on 2 January, April, July and October. Install instructions are in
the file. It runs from a clone at `~/Services/stock_api_V2`, because macOS
won't let launchd jobs read a checkout under Desktop, Documents or Downloads,
so the live record is that clone's `paper_portfolio*.csv`:

```bash
cd ~/Services/stock_api_V2 && python3 paper_portfolio.py status
```
