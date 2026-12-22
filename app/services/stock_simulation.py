"""
Stock Simulation Service

Runs trading simulations on a user-provided list of stocks.
Uses concurrent processing for efficient batch simulations.
"""

import time
from typing import Dict, Any, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import yfinance as yf

from app.services.trading_simulator import TradingSimulator, warmup_start
from app.services.signal_detector import is_valid_indicator, VALID_INDICATORS
from app.core.config import settings


class StockSimulationService:
    """
    Batch stock simulation service.

    Features:
    - Runs simulations on user-provided stock lists
    - Concurrent processing using ThreadPoolExecutor
    - Per-stock error handling (one failure doesn't fail entire request)
    - Aggregate statistics calculation
    """

    def __init__(self):
        self.trading_simulator = TradingSimulator()
        self.max_workers = settings.max_workers
        self.rate_limit_delay = settings.rate_limit_delay
        self.timeout = 30
        self.max_retries = 3
        self.retry_delay = 2

    def simulate(
        self,
        stock_list: List[str],
        period: str = "6mo",
        interval: str = "1d",
        buy_indicator: str = "macd",
        sell_indicator: str = "macd",
        buy_threshold: Optional[float] = None,
        sell_threshold: Optional[float] = None,
        stop_loss_pct: Optional[float] = None,
        take_profit_pct: Optional[float] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        include_trades: bool = True
    ) -> Dict[str, Any]:
        """
        Run trading simulations on a list of stocks.

        Args:
            stock_list: List of stock symbols to simulate
            period: Historical data period (e.g., '6mo', '1y')
            interval: Data interval (e.g., '1d')
            buy_indicator: Indicator for buy signals ('macd' or 'kdj')
            sell_indicator: Indicator for sell signals ('macd' or 'kdj')
            buy_threshold: Custom KDJ buy threshold
            sell_threshold: Custom KDJ sell threshold
            stop_loss_pct: Stop loss percentage (e.g., 5.0 for 5%)
            take_profit_pct: Take profit percentage (e.g., 10.0 for 10%)
            start_date: Start date for historical data (YYYY-MM-DD format, overrides period)
            end_date: End date for historical data (YYYY-MM-DD format, overrides period)
            include_trades: Whether to include detailed trades in response

        Returns:
            Dictionary with simulation results, aggregate statistics, and errors
        """
        # Validate indicators
        if not is_valid_indicator(buy_indicator):
            return {"error": f"Invalid buy indicator. Must be one of {VALID_INDICATORS}, or a '+' combination such as 'macd+kdj'"}
        if not is_valid_indicator(sell_indicator):
            return {"error": f"Invalid sell indicator. Must be one of {VALID_INDICATORS}, or a '+' combination such as 'macd+kdj'"}

        if not stock_list:
            return {"error": "No stocks provided for simulation"}

        # Normalize stock symbols to uppercase
        stock_list = [s.upper() for s in stock_list]

        print(f"Running simulations on {len(stock_list)} stocks...")

        # Run simulations concurrently
        results, errors = self._run_simulations(
            stock_list, buy_indicator, sell_indicator,
            period, interval, buy_threshold, sell_threshold,
            stop_loss_pct, take_profit_pct, start_date, end_date, include_trades
        )

        # Calculate aggregate statistics
        aggregate_stats = self._calculate_aggregate_statistics(results)

        # Build simulation parameters for response
        parameters = {
            "buy_indicator": buy_indicator,
            "sell_indicator": sell_indicator,
            "interval": interval,
            "buy_threshold": buy_threshold,
            "sell_threshold": sell_threshold,
            "stop_loss_pct": stop_loss_pct,
            "take_profit_pct": take_profit_pct
        }

        if start_date and end_date:
            parameters["start_date"] = start_date
            parameters["end_date"] = end_date
        else:
            parameters["period"] = period

        return {
            "simulation_summary": {
                "total_stocks": len(stock_list),
                "successful": len(results),
                "failed": len(errors),
                "period": period if not start_date else None,
                "start_date": start_date,
                "end_date": end_date,
                "parameters": parameters
            },
            "aggregate_statistics": aggregate_stats,
            "results": results,
            "errors": errors
        }

    def _run_simulations(
        self,
        stocks: List[str],
        buy_indicator: str,
        sell_indicator: str,
        period: str,
        interval: str,
        buy_threshold: Optional[float],
        sell_threshold: Optional[float],
        stop_loss_pct: Optional[float],
        take_profit_pct: Optional[float],
        start_date: Optional[str],
        end_date: Optional[str],
        include_trades: bool
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
        """Run simulations concurrently and collect results."""
        results = []
        errors = []

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(
                    self._simulate_single_stock,
                    symbol, buy_indicator, sell_indicator,
                    period, interval, buy_threshold, sell_threshold,
                    stop_loss_pct, take_profit_pct, start_date, end_date, include_trades
                ): symbol for symbol in stocks
            }

            for future in as_completed(futures):
                symbol = futures[future]
                try:
                    result = future.result(timeout=self.timeout)
                    if result and "error" not in result:
                        results.append(result)
                    else:
                        error_msg = result.get("error", "Unknown error") if result else "Unknown error"
                        errors.append({"stock": symbol, "error": error_msg})
                except Exception as e:
                    print(f"Error simulating {symbol}: {e}")
                    errors.append({"stock": symbol, "error": str(e)})

        return results, errors

    def _simulate_single_stock(
        self,
        symbol: str,
        buy_indicator: str,
        sell_indicator: str,
        period: str,
        interval: str,
        buy_threshold: Optional[float],
        sell_threshold: Optional[float],
        stop_loss_pct: Optional[float],
        take_profit_pct: Optional[float],
        start_date: Optional[str],
        end_date: Optional[str],
        include_trades: bool
    ) -> Optional[Dict[str, Any]]:
        """Simulate trading for a single stock with retry logic."""
        for attempt in range(self.max_retries):
            try:
                time.sleep(self.rate_limit_delay)

                # Fetch historical data
                ticker = yf.Ticker(symbol)
                if start_date and end_date:
                    # Fetch extra bars before start_date to warm up the indicators;
                    # the simulator trades only from start_date on.
                    df = ticker.history(start=warmup_start(start_date, interval), end=end_date,
                                        interval=interval, auto_adjust=True)
                else:
                    df = ticker.history(period=period, interval=interval, auto_adjust=True)

                if df.empty or len(df) < 50:
                    return {"error": f"Insufficient data for {symbol}"}

                # Run simulation
                result = self.trading_simulator.simulate(
                    df, buy_indicator, sell_indicator,
                    buy_threshold, sell_threshold, stop_loss_pct, take_profit_pct,
                    trade_start=start_date if (start_date and end_date) else None,
                )

                if "error" in result:
                    return result

                # Add stock symbol
                result["stock"] = symbol

                # Optionally remove trades to reduce response size
                if not include_trades:
                    result.pop("trades", None)

                return result

            except Exception as e:
                error_msg = str(e).lower()
                if "rate limit" in error_msg or "too many requests" in error_msg:
                    if attempt < self.max_retries - 1:
                        time.sleep(self.retry_delay)
                        continue
                return {"error": f"Error simulating {symbol}: {str(e)}"}

        return {"error": f"Failed to simulate {symbol} after {self.max_retries} attempts"}

    def _calculate_aggregate_statistics(
        self,
        results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Calculate aggregate statistics across all successful simulations."""
        if not results:
            return {
                "avg_return_percentage": 0,
                "avg_success_rate": 0,
                "total_trades": 0,
                "best_performer": None,
                "worst_performer": None
            }

        # Extract metrics from results
        return_percentages = []
        success_rates = []
        total_trades = 0
        best_performer = None
        worst_performer = None
        best_return = float('-inf')
        worst_return = float('inf')

        for result in results:
            summary = result.get("trading_summary", {})
            return_pct = summary.get("return_percentage", 0)
            success_rate = summary.get("success_rate", 0)
            trades = summary.get("total_trades", 0)

            return_percentages.append(return_pct)
            success_rates.append(success_rate)
            total_trades += trades

            # Track best/worst performers
            if return_pct > best_return:
                best_return = return_pct
                best_performer = {
                    "stock": result.get("stock"),
                    "return_percentage": return_pct
                }

            if return_pct < worst_return:
                worst_return = return_pct
                worst_performer = {
                    "stock": result.get("stock"),
                    "return_percentage": return_pct
                }

        return {
            "avg_return_percentage": round(sum(return_percentages) / len(return_percentages), 2),
            "avg_success_rate": round(sum(success_rates) / len(success_rates), 2),
            "total_trades": total_trades,
            "best_performer": best_performer,
            "worst_performer": worst_performer
        }

    def get_simulation_info(self) -> Dict[str, Any]:
        """Return available options and documentation for simulation parameters."""
        return {
            "description": "Run trading simulations on a list of stocks",
            "parameters": {
                "stock_list": {
                    "type": "list of strings",
                    "required": True,
                    "description": "List of stock symbols to simulate (max 100)",
                    "example": ["AAPL", "MSFT", "GOOGL"]
                },
                "period": {
                    "type": "string",
                    "required": False,
                    "default": "6mo",
                    "options": ["1mo", "3mo", "6mo", "1y", "2y", "5y"],
                    "description": "Historical data period (ignored if start_date/end_date provided)"
                },
                "start_date": {
                    "type": "date (YYYY-MM-DD)",
                    "required": False,
                    "description": "Start date for historical data (overrides period)"
                },
                "end_date": {
                    "type": "date (YYYY-MM-DD)",
                    "required": False,
                    "description": "End date for historical data (overrides period)"
                },
                "interval": {
                    "type": "string",
                    "required": False,
                    "default": "1d",
                    "options": ["1d", "1wk", "1mo"],
                    "description": "Data interval"
                },
                "buy_indicator": {
                    "type": "string",
                    "required": False,
                    "default": "macd",
                    "options": ["macd", "kdj"],
                    "description": "Indicator for buy signals"
                },
                "sell_indicator": {
                    "type": "string",
                    "required": False,
                    "default": "macd",
                    "options": ["macd", "kdj"],
                    "description": "Indicator for sell signals"
                },
                "buy_threshold": {
                    "type": "float",
                    "required": False,
                    "description": "Custom KDJ buy threshold (default: 20)"
                },
                "sell_threshold": {
                    "type": "float",
                    "required": False,
                    "description": "Custom KDJ sell threshold (default: 80)"
                },
                "stop_loss_pct": {
                    "type": "float",
                    "required": False,
                    "description": "Stop loss percentage (e.g., 5.0 for 5%)"
                },
                "take_profit_pct": {
                    "type": "float",
                    "required": False,
                    "description": "Take profit percentage (e.g., 10.0 for 10%)"
                },
                "include_trades": {
                    "type": "boolean",
                    "required": False,
                    "default": True,
                    "description": "Whether to include detailed trades in response"
                }
            }
        }
