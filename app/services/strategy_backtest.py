"""
Strategy Backtest Service

Orchestrates backtesting by:
1. Running market scanner on historical periods to select stocks
2. Trading selected stocks in a future out-of-sample period
3. Comparing in-sample vs out-of-sample performance
"""

from typing import Dict, Any, List, Optional, Set
from datetime import date

from app.services.market_scanner import MarketScanner


class StrategyBacktestService:
    """
    Simulates the real trading workflow for backtesting.

    Workflow:
    1. Selection Phase: Run market scanner on multiple historical periods
    2. Combine Results: Union or intersection of top stocks across periods
    3. Trading Phase: Trade selected stocks in the out-of-sample period
    4. Compare: Analyze in-sample vs out-of-sample performance
    """

    def __init__(self):
        self.market_scanner = MarketScanner()

    def run_backtest(
        self,
        selection_periods: List[Dict[str, Any]],
        selection_combine_mode: str,
        selection_top_n: int,
        trading_start_date: date,
        trading_end_date: date,
        buy_indicator: str,
        sell_indicator: str,
        interval: str = "1d",
        buy_threshold: Optional[float] = None,
        sell_threshold: Optional[float] = None,
        min_trades: int = 3,
        stock_list: Optional[List[str]] = None,
        market_cap: Optional[List[str]] = None,
        stop_loss_pct: Optional[float] = None,
        take_profit_pct: Optional[float] = None,
        exclude_rules: Optional[List[Dict[str, Any]]] = None,
        sort_rules: Optional[List[Dict[str, str]]] = None
    ) -> Dict[str, Any]:
        """
        Run the full backtest workflow.

        Args:
            selection_periods: List of periods with start_date, end_date, label
            selection_combine_mode: 'union' or 'intersection'
            selection_top_n: Number of top stocks to select per period
            trading_start_date: Start of out-of-sample trading period
            trading_end_date: End of out-of-sample trading period
            buy_indicator: Indicator for buy signals
            sell_indicator: Indicator for sell signals
            interval: Data interval
            buy_threshold: Custom KDJ buy threshold
            sell_threshold: Custom KDJ sell threshold
            min_trades: Minimum trades required
            stock_list: Custom stock list to scan
            market_cap: Market cap categories
            stop_loss_pct: Stop loss percentage
            take_profit_pct: Take profit percentage
            exclude_rules: Rules for filtering stocks
            sort_rules: Rules for sorting stocks

        Returns:
            Dictionary with selection phase, trading phase, and comparison results
        """
        # Phase 1: Selection
        selection_result = self._run_selection_phase(
            selection_periods=selection_periods,
            selection_top_n=selection_top_n,
            selection_combine_mode=selection_combine_mode,
            buy_indicator=buy_indicator,
            sell_indicator=sell_indicator,
            interval=interval,
            buy_threshold=buy_threshold,
            sell_threshold=sell_threshold,
            min_trades=min_trades,
            stock_list=stock_list,
            market_cap=market_cap,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
            exclude_rules=exclude_rules,
            sort_rules=sort_rules
        )

        if "error" in selection_result:
            return selection_result

        selected_stocks = selection_result["selected_stocks"]

        if not selected_stocks:
            return {
                "error": "No stocks selected after combining periods. Try using 'union' mode or adjusting selection criteria."
            }

        # Phase 2: Trading
        trading_result = self._run_trading_phase(
            stocks=selected_stocks,
            start_date=trading_start_date,
            end_date=trading_end_date,
            buy_indicator=buy_indicator,
            sell_indicator=sell_indicator,
            interval=interval,
            buy_threshold=buy_threshold,
            sell_threshold=sell_threshold,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct
        )

        # Phase 3: Comparison
        comparison = self._compare_performance(
            selection_result=selection_result,
            trading_result=trading_result
        )

        return {
            "request_summary": {
                "selection_periods": len(selection_periods),
                "selection_combine_mode": selection_combine_mode,
                "selection_top_n": selection_top_n,
                "trading_period": {
                    "start_date": str(trading_start_date),
                    "end_date": str(trading_end_date)
                },
                "buy_indicator": buy_indicator,
                "sell_indicator": sell_indicator,
                "stop_loss_pct": stop_loss_pct,
                "take_profit_pct": take_profit_pct
            },
            "selection_phase": selection_result,
            "trading_phase": trading_result,
            "performance_comparison": comparison
        }

    def _run_selection_phase(
        self,
        selection_periods: List[Dict[str, Any]],
        selection_top_n: int,
        selection_combine_mode: str,
        buy_indicator: str,
        sell_indicator: str,
        interval: str,
        buy_threshold: Optional[float],
        sell_threshold: Optional[float],
        min_trades: int,
        stock_list: Optional[List[str]],
        market_cap: Optional[List[str]],
        stop_loss_pct: Optional[float],
        take_profit_pct: Optional[float],
        exclude_rules: Optional[List[Dict[str, Any]]],
        sort_rules: Optional[List[Dict[str, str]]]
    ) -> Dict[str, Any]:
        """Run market scanner on each selection period."""
        period_results = []
        all_stocks_sets: List[Set[str]] = []
        period_performance: Dict[str, Dict[str, float]] = {}

        for period in selection_periods:
            start_date = period["start_date"]
            end_date = period["end_date"]
            label = period.get("label") or f"{start_date} to {end_date}"

            # Run market scanner for this period
            scan_result = self.market_scanner.scan(
                buy_indicator=buy_indicator,
                sell_indicator=sell_indicator,
                interval=interval,
                buy_threshold=buy_threshold,
                sell_threshold=sell_threshold,
                min_trades=min_trades,
                stock_list=stock_list,
                market_cap=market_cap,
                top_n=selection_top_n,
                exclude_rules=exclude_rules,
                sort_rules=sort_rules,
                stop_loss_pct=stop_loss_pct,
                take_profit_pct=take_profit_pct,
                start_date=str(start_date),
                end_date=str(end_date)
            )

            if "error" in scan_result:
                return {"error": f"Selection scan failed for period '{label}': {scan_result['error']}"}

            top_stocks = scan_result.get("top_stocks", [])
            top_results = scan_result.get("top_results", [])

            # Store performance data for each stock in this period
            for result in top_results:
                stock = result["stock"]
                if stock not in period_performance:
                    period_performance[stock] = {}
                period_performance[stock][label] = {
                    "return_percentage": result["trading_summary"]["return_percentage"],
                    "success_rate": result["trading_summary"]["success_rate"],
                    "total_trades": result["trading_summary"]["total_trades"]
                }

            all_stocks_sets.append(set(top_stocks))

            period_results.append({
                "label": label,
                "start_date": str(start_date),
                "end_date": str(end_date),
                "top_stocks": top_stocks,
                "scan_summary": scan_result.get("scan_summary", {})
            })

        # Combine stocks based on mode
        if selection_combine_mode == "intersection":
            if all_stocks_sets:
                selected_stocks = list(set.intersection(*all_stocks_sets))
            else:
                selected_stocks = []
        else:  # union
            if all_stocks_sets:
                selected_stocks = list(set.union(*all_stocks_sets))
            else:
                selected_stocks = []

        # Calculate average selection performance for selected stocks
        selection_avg_returns = []
        selection_avg_success_rates = []

        for stock in selected_stocks:
            if stock in period_performance:
                stock_returns = [p["return_percentage"] for p in period_performance[stock].values()]
                stock_success = [p["success_rate"] for p in period_performance[stock].values()]
                if stock_returns:
                    selection_avg_returns.append(sum(stock_returns) / len(stock_returns))
                if stock_success:
                    selection_avg_success_rates.append(sum(stock_success) / len(stock_success))

        return {
            "periods": period_results,
            "combine_mode": selection_combine_mode,
            "selected_stocks": selected_stocks,
            "selection_count": len(selected_stocks),
            "aggregate_selection_performance": {
                "avg_return_percentage": round(sum(selection_avg_returns) / len(selection_avg_returns), 2) if selection_avg_returns else 0,
                "avg_success_rate": round(sum(selection_avg_success_rates) / len(selection_avg_success_rates), 2) if selection_avg_success_rates else 0
            },
            "stock_selection_details": period_performance
        }

    def _run_trading_phase(
        self,
        stocks: List[str],
        start_date: date,
        end_date: date,
        buy_indicator: str,
        sell_indicator: str,
        interval: str,
        buy_threshold: Optional[float],
        sell_threshold: Optional[float],
        stop_loss_pct: Optional[float],
        take_profit_pct: Optional[float]
    ) -> Dict[str, Any]:
        """Trade selected stocks in the out-of-sample period."""
        # Run market scanner on selected stocks for the trading period
        scan_result = self.market_scanner.scan(
            buy_indicator=buy_indicator,
            sell_indicator=sell_indicator,
            interval=interval,
            buy_threshold=buy_threshold,
            sell_threshold=sell_threshold,
            min_trades=0,  # Accept any number of trades in trading phase
            stock_list=stocks,
            top_n=len(stocks),  # Get all stocks
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
            start_date=str(start_date),
            end_date=str(end_date)
        )

        if "error" in scan_result:
            return {
                "start_date": str(start_date),
                "end_date": str(end_date),
                "error": scan_result["error"],
                "aggregate_performance": {},
                "individual_results": []
            }

        top_results = scan_result.get("top_results", [])

        # Calculate aggregate performance
        returns = [r["trading_summary"]["return_percentage"] for r in top_results]
        success_rates = [r["trading_summary"]["success_rate"] for r in top_results]
        total_trades = [r["trading_summary"]["total_trades"] for r in top_results]

        return {
            "start_date": str(start_date),
            "end_date": str(end_date),
            "stocks_traded": len(top_results),
            "aggregate_performance": {
                "avg_return_percentage": round(sum(returns) / len(returns), 2) if returns else 0,
                "avg_success_rate": round(sum(success_rates) / len(success_rates), 2) if success_rates else 0,
                "total_trades": sum(total_trades),
                "min_return": round(min(returns), 2) if returns else 0,
                "max_return": round(max(returns), 2) if returns else 0
            },
            "individual_results": [
                {
                    "stock": r["stock"],
                    "return_percentage": r["trading_summary"]["return_percentage"],
                    "success_rate": r["trading_summary"]["success_rate"],
                    "total_trades": r["trading_summary"]["total_trades"],
                    "final_balance": r["trading_summary"]["final_balance"]
                }
                for r in top_results
            ]
        }

    def _compare_performance(
        self,
        selection_result: Dict[str, Any],
        trading_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Compare in-sample (selection) vs out-of-sample (trading) performance."""
        selection_avg = selection_result.get("aggregate_selection_performance", {})
        trading_avg = trading_result.get("aggregate_performance", {})

        selection_return = selection_avg.get("avg_return_percentage", 0)
        trading_return = trading_avg.get("avg_return_percentage", 0)

        selection_success = selection_avg.get("avg_success_rate", 0)
        trading_success = trading_avg.get("avg_success_rate", 0)

        return_difference = round(trading_return - selection_return, 2)
        success_difference = round(trading_success - selection_success, 2)

        # Count stocks that improved vs declined
        stock_details = selection_result.get("stock_selection_details", {})
        trading_individual = {r["stock"]: r for r in trading_result.get("individual_results", [])}

        stocks_improved = 0
        stocks_declined = 0

        for stock in selection_result.get("selected_stocks", []):
            if stock in stock_details and stock in trading_individual:
                # Get average selection return for this stock
                selection_periods_data = stock_details[stock]
                avg_selection_return = sum(p["return_percentage"] for p in selection_periods_data.values()) / len(selection_periods_data)
                trading_stock_return = trading_individual[stock]["return_percentage"]

                if trading_stock_return >= avg_selection_return:
                    stocks_improved += 1
                else:
                    stocks_declined += 1

        # Generate summary
        if return_difference > 5:
            summary = "Strategy outperformed in out-of-sample period"
        elif return_difference < -5:
            summary = "Strategy underperformed in out-of-sample period"
        else:
            summary = "Strategy performed similarly in out-of-sample period"

        return {
            "selection_avg_return": selection_return,
            "trading_avg_return": trading_return,
            "return_difference": return_difference,
            "selection_avg_success_rate": selection_success,
            "trading_avg_success_rate": trading_success,
            "success_rate_difference": success_difference,
            "stocks_that_improved": stocks_improved,
            "stocks_that_declined": stocks_declined,
            "correlation_summary": summary
        }
