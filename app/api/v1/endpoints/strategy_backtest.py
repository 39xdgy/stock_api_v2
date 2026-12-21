"""
Strategy Backtest Endpoint

POST /api/v1/strategy_backtest/simulate
Simulates the real trading workflow:
1. Selection Phase: Run market scanner on historical periods
2. Trading Phase: Trade selected stocks in a future period
3. Comparison: Compare in-sample vs out-of-sample results
"""

from fastapi import APIRouter, HTTPException, status
from typing import Dict, Any

from app.schemas.requests import StrategyBacktestRequest
from app.services.strategy_backtest import StrategyBacktestService

router = APIRouter()
strategy_backtest_service = StrategyBacktestService()


@router.post("/simulate")
async def simulate_backtest(request: StrategyBacktestRequest) -> Dict[str, Any]:
    """
    Simulate a strategy backtest with selection and trading phases.

    This endpoint simulates the real trading workflow:

    **1. Selection Phase:**
    Run the market scanner on each selection period to find top performing stocks.
    Multiple periods (e.g., 1Y, 6Mo, 3Mo) allow testing consistency across timeframes.

    **2. Combine Results:**
    - `intersection`: Only stocks that appear in ALL periods (most conservative)
    - `union`: Stocks that appear in ANY period (more stocks selected)

    **3. Trading Phase:**
    Trade the selected stocks in the out-of-sample period to see actual performance.

    **4. Performance Comparison:**
    Compare the average returns from selection periods (in-sample) vs trading period (out-of-sample).
    This reveals if the strategy overfits to historical data.

    **Example Request:**
    ```json
    {
      "selection_periods": [
        {"start_date": "2024-01-01", "end_date": "2024-12-31", "label": "1Y"},
        {"start_date": "2024-07-01", "end_date": "2024-12-31", "label": "6Mo"}
      ],
      "selection_combine_mode": "intersection",
      "selection_top_n": 10,
      "trading_start_date": "2025-01-01",
      "trading_end_date": "2025-12-31",
      "buy_indicator": "macd",
      "sell_indicator": "macd",
      "market_cap": ["large_cap"]
    }
    ```
    """
    try:
        # Convert exclude rules to dicts
        exclude_rules = None
        if request.exclude:
            exclude_rules = [rule.model_dump() for rule in request.exclude]

        # Convert sort rules to dicts
        sort_rules = None
        if request.sort:
            sort_rules = [rule.model_dump() for rule in request.sort]

        # Convert selection periods to dicts
        selection_periods = [
            {
                "start_date": period.start_date,
                "end_date": period.end_date,
                "label": period.label
            }
            for period in request.selection_periods
        ]

        # Run backtest
        result = strategy_backtest_service.run_backtest(
            selection_periods=selection_periods,
            selection_combine_mode=request.selection_combine_mode,
            selection_top_n=request.selection_top_n,
            trading_start_date=request.trading_start_date,
            trading_end_date=request.trading_end_date,
            buy_indicator=request.buy_indicator,
            sell_indicator=request.sell_indicator,
            interval=request.interval,
            buy_threshold=request.buy_threshold,
            sell_threshold=request.sell_threshold,
            min_trades=request.min_trades,
            stock_list=request.stock_list,
            market_cap=request.market_cap,
            stop_loss_pct=request.stop_loss_pct,
            take_profit_pct=request.take_profit_pct,
            exclude_rules=exclude_rules,
            sort_rules=sort_rules
        )

        if "error" in result:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=result["error"]
            )

        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error in strategy backtest: {str(e)}"
        )


@router.get("/info")
async def get_backtest_info() -> Dict[str, Any]:
    """
    Get parameter documentation for the strategy backtest endpoint.

    Returns information about available options and example configurations.
    """
    return {
        "description": "Strategy backtest simulates the real trading workflow with selection and trading phases",
        "parameters": {
            "selection_periods": {
                "description": "List of date ranges to run market scanner on (1-5 periods)",
                "example": [
                    {"start_date": "2024-01-01", "end_date": "2024-12-31", "label": "1Y"},
                    {"start_date": "2024-07-01", "end_date": "2024-12-31", "label": "6Mo"},
                    {"start_date": "2024-10-01", "end_date": "2024-12-31", "label": "3Mo"}
                ]
            },
            "selection_combine_mode": {
                "options": ["intersection", "union"],
                "default": "intersection",
                "description": "intersection = stocks in ALL periods, union = stocks in ANY period"
            },
            "selection_top_n": {
                "default": 10,
                "range": "1-100",
                "description": "Number of top stocks to select from each period"
            },
            "trading_start_date": {
                "description": "Start of out-of-sample trading period (must be after all selection periods)",
                "format": "YYYY-MM-DD"
            },
            "trading_end_date": {
                "description": "End of out-of-sample trading period",
                "format": "YYYY-MM-DD"
            },
            "buy_indicator": {
                "options": ["macd", "kdj"],
                "default": "macd"
            },
            "sell_indicator": {
                "options": ["macd", "kdj"],
                "default": "macd"
            },
            "market_cap": {
                "options": ["mega_cap", "large_cap", "mid_cap", "small_cap", "micro_cap", "all"],
                "default": None
            }
        },
        "example_request": {
            "selection_periods": [
                {"start_date": "2024-01-01", "end_date": "2024-12-31", "label": "1Y"},
                {"start_date": "2024-07-01", "end_date": "2024-12-31", "label": "6Mo"},
                {"start_date": "2024-10-01", "end_date": "2024-12-31", "label": "3Mo"}
            ],
            "selection_combine_mode": "intersection",
            "selection_top_n": 10,
            "trading_start_date": "2025-01-01",
            "trading_end_date": "2025-06-30",
            "buy_indicator": "macd",
            "sell_indicator": "macd",
            "market_cap": ["large_cap"]
        },
        "response_structure": {
            "request_summary": "Echo of key request parameters",
            "selection_phase": {
                "periods": "Results for each selection period",
                "selected_stocks": "Final list of stocks after combining",
                "aggregate_selection_performance": "Average metrics from selection periods"
            },
            "trading_phase": {
                "aggregate_performance": "Average metrics from trading period",
                "individual_results": "Per-stock trading results"
            },
            "performance_comparison": {
                "selection_avg_return": "In-sample average return",
                "trading_avg_return": "Out-of-sample average return",
                "return_difference": "Difference (positive = outperformed)",
                "correlation_summary": "Human-readable summary"
            }
        }
    }
