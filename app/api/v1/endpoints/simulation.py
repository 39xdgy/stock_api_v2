"""
Simulation Endpoints

API endpoints for running trading simulations on user-provided stock lists.
"""

from fastapi import APIRouter, HTTPException

from app.schemas.requests import SimulationRequest
from app.services.stock_simulation import StockSimulationService

router = APIRouter()

# Initialize service
simulation_service = StockSimulationService()


@router.post("/run")
async def run_simulation(request: SimulationRequest):
    """
    Run trading simulation on a list of stocks.

    Simulates paper trading using the specified indicators and parameters.
    Returns individual stock results and aggregate statistics.

    - **stock_list**: List of stock symbols to simulate (required, max 100)
    - **period**: Historical data period (default: 6mo)
    - **start_date/end_date**: Specific date range (overrides period)
    - **buy_indicator/sell_indicator**: Trading indicators (macd or kdj)
    - **stop_loss_pct/take_profit_pct**: Risk management settings
    - **include_trades**: Whether to include detailed trade history
    """
    try:
        # Convert date objects to strings if provided
        start_date = request.start_date.isoformat() if request.start_date else None
        end_date = request.end_date.isoformat() if request.end_date else None

        result = simulation_service.simulate(
            stock_list=request.stock_list,
            period=request.period,
            interval=request.interval,
            buy_indicator=request.buy_indicator,
            sell_indicator=request.sell_indicator,
            buy_threshold=request.buy_threshold,
            sell_threshold=request.sell_threshold,
            stop_loss_pct=request.stop_loss_pct,
            take_profit_pct=request.take_profit_pct,
            start_date=start_date,
            end_date=end_date,
            include_trades=request.include_trades
        )

        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])

        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/info")
async def get_simulation_info():
    """
    Get parameter documentation for the simulation endpoint.

    Returns available options and descriptions for all simulation parameters.
    """
    return simulation_service.get_simulation_info()
