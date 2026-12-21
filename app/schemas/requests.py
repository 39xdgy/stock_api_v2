"""
Request Models

Pydantic models for API request validation.
"""

from datetime import date
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator, model_validator, ValidationInfo


class ExcludeRule(BaseModel):
    """
    Rule for filtering out stocks from scan results.
    
    Example: {"field": "return_percentage", "operator": "<", "value": 10}
    This would exclude stocks with return_percentage less than 10%.
    """
    field: str = Field(
        ...,
        description="Field to check (e.g., return_percentage, success_rate)"
    )
    operator: str = Field(
        ...,
        description="Comparison operator: <, >, <=, >=, ==, !="
    )
    value: float = Field(
        ...,
        description="Value to compare against"
    )
    
    @field_validator('operator')
    @classmethod
    def validate_operator(cls, v):
        valid_operators = ['<', '>', '<=', '>=', '==', '!=']
        if v not in valid_operators:
            raise ValueError(f"Operator must be one of: {valid_operators}")
        return v


class SortRule(BaseModel):
    """
    Rule for sorting scan results.
    
    Example: {"field": "success_rate", "order": "desc"}
    Multiple rules can be provided for tie-breaking.
    """
    field: str = Field(
        ...,
        description="Field to sort by (e.g., success_rate, return_percentage)"
    )
    order: str = Field(
        default="desc",
        description="Sort order: asc or desc"
    )
    
    @field_validator('order')
    @classmethod
    def validate_order(cls, v):
        if v.lower() not in ['asc', 'desc']:
            raise ValueError("Order must be 'asc' or 'desc'")
        return v.lower()


class MarketScanRequest(BaseModel):
    """
    Request model for market scanner endpoint.
    
    Scans the market for stocks based on technical indicators
    and applies filtering/sorting rules.
    """
    buy_indicator: str = Field(
        default="macd",
        description="Indicator for buy signals: macd or kdj"
    )
    sell_indicator: str = Field(
        default="macd",
        description="Indicator for sell signals: macd or kdj"
    )
    period: str = Field(
        default="6mo",
        description="Historical data period: 1mo, 3mo, 6mo, 1y, 2y"
    )
    interval: str = Field(
        default="1d",
        description="Data interval: 1d or 1wk"
    )
    buy_threshold: Optional[float] = Field(
        default=None,
        description="Custom KDJ buy threshold (default: 20)"
    )
    sell_threshold: Optional[float] = Field(
        default=None,
        description="Custom KDJ sell threshold (default: 80)"
    )
    min_trades: int = Field(
        default=3,
        ge=1,
        description="Minimum number of trades required"
    )
    stock_list: Optional[List[str]] = Field(
        default=None,
        description="Custom list of stock symbols to scan"
    )
    market_cap: Optional[List[str]] = Field(
        default=None,
        description="Market cap categories: mega_cap, large_cap, mid_cap, small_cap, micro_cap, all"
    )
    top_n: int = Field(
        default=10,
        ge=1,
        le=1000,
        description="Maximum number of results to return"
    )
    stop_loss_pct: Optional[float] = Field(
        default=None,
        ge=0.1,
        le=50.0,
        description="Stop loss percentage (e.g., 5.0 for 5%). If price drops this % below entry, position is closed."
    )
    take_profit_pct: Optional[float] = Field(
        default=None,
        ge=0.1,
        le=100.0,
        description="Take profit percentage (e.g., 10.0 for 10%). If price rises this % above entry, position is closed to lock in gains."
    )
    exclude: Optional[List[ExcludeRule]] = Field(
        default=None,
        description="Rules for filtering out stocks"
    )
    sort: Optional[List[SortRule]] = Field(
        default=None,
        description="Rules for sorting results (first = primary, rest = tie-breakers)"
    )
    # New filters to reduce overfitting
    rsi_filter: Optional[bool] = Field(
        default=None,
        description="Enable RSI confirmation filter. Buy signals require RSI < 70, sell signals require RSI > 30"
    )
    rsi_buy_max: Optional[float] = Field(
        default=70,
        ge=0,
        le=100,
        description="Maximum RSI value for buy signals (default: 70). Lower values = more conservative"
    )
    rsi_sell_min: Optional[float] = Field(
        default=30,
        ge=0,
        le=100,
        description="Minimum RSI value for sell signals (default: 30). Higher values = more conservative"
    )
    volume_filter: Optional[bool] = Field(
        default=None,
        description="Enable volume confirmation filter. Signals require volume > 1.5x 20-day average"
    )
    volume_multiplier: Optional[float] = Field(
        default=1.5,
        ge=1.0,
        le=5.0,
        description="Volume must be this multiple of 20-day average (default: 1.5x)"
    )
    trend_filter: Optional[bool] = Field(
        default=None,
        description="Enable trend filter. Buy signals require price > 200-day SMA, sell signals require price < 200-day SMA"
    )
    trend_sma_period: Optional[int] = Field(
        default=200,
        ge=20,
        le=500,
        description="SMA period for trend filter (default: 200)"
    )
    max_success_rate: Optional[float] = Field(
        default=None,
        ge=0,
        le=100,
        description="Maximum success rate filter. Excludes 'too perfect' results that may be overfitting (e.g., 95 excludes 100% success stocks)"
    )

    @field_validator('buy_indicator', 'sell_indicator')
    @classmethod
    def validate_indicator(cls, v):
        # Support single indicators and combinations (e.g., "macd+kdj")
        valid_single = ['macd', 'kdj', 'rsi']
        indicator_lower = v.lower()

        # Check for combination mode
        if '+' in indicator_lower:
            parts = [p.strip() for p in indicator_lower.split('+')]
            for part in parts:
                if part not in valid_single:
                    raise ValueError(f"Invalid indicator '{part}'. Must be one of: {valid_single}")
            return indicator_lower

        if indicator_lower not in valid_single:
            raise ValueError(f"Indicator must be one of: {valid_single} (or combine with '+', e.g., 'macd+kdj')")
        return indicator_lower

    @field_validator('period')
    @classmethod
    def validate_period(cls, v):
        valid_periods = ['1mo', '3mo', '6mo', '1y', '2y', '5y']
        if v not in valid_periods:
            raise ValueError(f"Period must be one of: {valid_periods}")
        return v
    
    @field_validator('interval')
    @classmethod
    def validate_interval(cls, v):
        valid_intervals = ['1d', '1wk', '1mo']
        if v not in valid_intervals:
            raise ValueError(f"Interval must be one of: {valid_intervals}")
        return v
    
    @field_validator('market_cap')
    @classmethod
    def validate_market_cap(cls, v):
        if v is None:
            return v
        valid_caps = ['mega_cap', 'large_cap', 'mid_cap', 'small_cap', 'micro_cap', 'all']
        for cap in v:
            if cap not in valid_caps:
                raise ValueError(f"Market cap must be one of: {valid_caps}")
        return v


class SimulationRequest(BaseModel):
    """
    Request model for stock simulation endpoint.

    Runs trading simulations on a user-provided list of stocks.
    """
    stock_list: List[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of stock symbols to simulate (max 100)"
    )
    period: str = Field(
        default="6mo",
        description="Historical data period: 1mo, 3mo, 6mo, 1y, 2y, 5y"
    )
    start_date: Optional[date] = Field(
        default=None,
        description="Start date for historical data (YYYY-MM-DD, overrides period)"
    )
    end_date: Optional[date] = Field(
        default=None,
        description="End date for historical data (YYYY-MM-DD, overrides period)"
    )
    interval: str = Field(
        default="1d",
        description="Data interval: 1d, 1wk, 1mo"
    )
    buy_indicator: str = Field(
        default="macd",
        description="Indicator for buy signals: macd or kdj"
    )
    sell_indicator: str = Field(
        default="macd",
        description="Indicator for sell signals: macd or kdj"
    )
    buy_threshold: Optional[float] = Field(
        default=None,
        description="Custom KDJ buy threshold (default: 20)"
    )
    sell_threshold: Optional[float] = Field(
        default=None,
        description="Custom KDJ sell threshold (default: 80)"
    )
    stop_loss_pct: Optional[float] = Field(
        default=None,
        ge=0.1,
        le=50.0,
        description="Stop loss percentage (e.g., 5.0 for 5%)"
    )
    take_profit_pct: Optional[float] = Field(
        default=None,
        ge=0.1,
        le=100.0,
        description="Take profit percentage (e.g., 10.0 for 10%)"
    )
    include_trades: bool = Field(
        default=True,
        description="Include detailed trades in response"
    )

    @field_validator('stock_list')
    @classmethod
    def validate_stocks(cls, v):
        # Convert to uppercase
        return [s.upper() for s in v]

    @field_validator('buy_indicator', 'sell_indicator')
    @classmethod
    def validate_indicator(cls, v):
        valid_single = ['macd', 'kdj', 'rsi']
        indicator_lower = v.lower()
        if '+' in indicator_lower:
            parts = [p.strip() for p in indicator_lower.split('+')]
            for part in parts:
                if part not in valid_single:
                    raise ValueError(f"Invalid indicator '{part}'. Must be one of: {valid_single}")
            return indicator_lower
        if indicator_lower not in valid_single:
            raise ValueError(f"Indicator must be one of: {valid_single} (or combine with '+', e.g., 'macd+kdj')")
        return indicator_lower

    @field_validator('period')
    @classmethod
    def validate_period(cls, v):
        valid_periods = ['1mo', '3mo', '6mo', '1y', '2y', '5y']
        if v not in valid_periods:
            raise ValueError(f"Period must be one of: {valid_periods}")
        return v

    @field_validator('interval')
    @classmethod
    def validate_interval(cls, v):
        valid_intervals = ['1d', '1wk', '1mo']
        if v not in valid_intervals:
            raise ValueError(f"Interval must be one of: {valid_intervals}")
        return v

    @model_validator(mode='after')
    def validate_dates(self):
        # If one date is provided, both must be provided
        if (self.start_date is None) != (self.end_date is None):
            raise ValueError("Both start_date and end_date must be provided together")
        # Validate date order if both are provided
        if self.start_date and self.end_date:
            if self.start_date >= self.end_date:
                raise ValueError("start_date must be before end_date")
        return self


class TradingSignalsRequest(BaseModel):
    """
    Request model for trading signals endpoint.
    
    Gets current trading signals for a list of stocks.
    """
    stocks: List[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of stock symbols to analyze (max 100)"
    )
    buy_indicator: str = Field(
        default="macd",
        description="Indicator for buy signals: macd or kdj"
    )
    sell_indicator: str = Field(
        default="macd",
        description="Indicator for sell signals: macd or kdj"
    )
    buy_threshold: Optional[float] = Field(
        default=None,
        description="Custom KDJ buy threshold (default: 20)"
    )
    sell_threshold: Optional[float] = Field(
        default=None,
        description="Custom KDJ sell threshold (default: 80)"
    )
    period: str = Field(
        default="1mo",
        description="Data period for analysis: 1mo, 3mo, 6mo"
    )
    
    @field_validator('buy_indicator', 'sell_indicator')
    @classmethod
    def validate_indicator(cls, v):
        valid_single = ['macd', 'kdj', 'rsi']
        indicator_lower = v.lower()
        if '+' in indicator_lower:
            parts = [p.strip() for p in indicator_lower.split('+')]
            for part in parts:
                if part not in valid_single:
                    raise ValueError(f"Invalid indicator '{part}'. Must be one of: {valid_single}")
            return indicator_lower
        if indicator_lower not in valid_single:
            raise ValueError(f"Indicator must be one of: {valid_single} (or combine with '+', e.g., 'macd+kdj')")
        return indicator_lower

    @field_validator('stocks')
    @classmethod
    def validate_stocks(cls, v):
        # Convert to uppercase
        return [s.upper() for s in v]


class SelectionPeriodConfig(BaseModel):
    """
    Configuration for a selection period in strategy backtest.

    Defines a date range during which the market scanner runs to find top stocks.
    """
    start_date: date = Field(
        ...,
        description="Start date for the selection period (YYYY-MM-DD)"
    )
    end_date: date = Field(
        ...,
        description="End date for the selection period (YYYY-MM-DD)"
    )
    label: Optional[str] = Field(
        default=None,
        description="Optional label for this period (e.g., '1Y', '6Mo', '3Mo')"
    )

    @model_validator(mode='after')
    def validate_dates(self):
        if self.start_date >= self.end_date:
            raise ValueError("start_date must be before end_date")
        return self


class StrategyBacktestRequest(BaseModel):
    """
    Request model for strategy backtest endpoint.

    Simulates the real trading workflow:
    1. Selection Phase: Run market scanner on historical periods to find top stocks
    2. Trading Phase: Trade selected stocks in a future period
    3. Comparison: Compare in-sample vs out-of-sample results
    """
    selection_periods: List[SelectionPeriodConfig] = Field(
        ...,
        min_length=1,
        max_length=5,
        description="List of selection periods to run market scanner on (1-5 periods)"
    )
    selection_combine_mode: str = Field(
        default="intersection",
        description="How to combine stocks from multiple periods: 'union' (any period) or 'intersection' (all periods)"
    )
    selection_top_n: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Number of top stocks to select from each period"
    )
    trading_start_date: date = Field(
        ...,
        description="Start date for the trading/out-of-sample period (YYYY-MM-DD)"
    )
    trading_end_date: date = Field(
        ...,
        description="End date for the trading/out-of-sample period (YYYY-MM-DD)"
    )
    buy_indicator: str = Field(
        default="macd",
        description="Indicator for buy signals: macd or kdj"
    )
    sell_indicator: str = Field(
        default="macd",
        description="Indicator for sell signals: macd or kdj"
    )
    interval: str = Field(
        default="1d",
        description="Data interval: 1d or 1wk"
    )
    buy_threshold: Optional[float] = Field(
        default=None,
        description="Custom KDJ buy threshold (default: 20)"
    )
    sell_threshold: Optional[float] = Field(
        default=None,
        description="Custom KDJ sell threshold (default: 80)"
    )
    min_trades: int = Field(
        default=3,
        ge=1,
        description="Minimum number of trades required during selection"
    )
    stock_list: Optional[List[str]] = Field(
        default=None,
        description="Custom list of stock symbols to scan (overrides market_cap)"
    )
    market_cap: Optional[List[str]] = Field(
        default=None,
        description="Market cap categories: mega_cap, large_cap, mid_cap, small_cap, micro_cap, all"
    )
    stop_loss_pct: Optional[float] = Field(
        default=None,
        ge=0.1,
        le=50.0,
        description="Stop loss percentage (e.g., 5.0 for 5%)"
    )
    take_profit_pct: Optional[float] = Field(
        default=None,
        ge=0.1,
        le=100.0,
        description="Take profit percentage (e.g., 10.0 for 10%)"
    )
    exclude: Optional[List[ExcludeRule]] = Field(
        default=None,
        description="Rules for filtering out stocks during selection"
    )
    sort: Optional[List[SortRule]] = Field(
        default=None,
        description="Rules for sorting results during selection"
    )

    @field_validator('selection_combine_mode')
    @classmethod
    def validate_combine_mode(cls, v):
        valid_modes = ['union', 'intersection']
        if v.lower() not in valid_modes:
            raise ValueError(f"selection_combine_mode must be one of: {valid_modes}")
        return v.lower()

    @field_validator('buy_indicator', 'sell_indicator')
    @classmethod
    def validate_indicator(cls, v):
        valid_single = ['macd', 'kdj', 'rsi']
        indicator_lower = v.lower()
        if '+' in indicator_lower:
            parts = [p.strip() for p in indicator_lower.split('+')]
            for part in parts:
                if part not in valid_single:
                    raise ValueError(f"Invalid indicator '{part}'. Must be one of: {valid_single}")
            return indicator_lower
        if indicator_lower not in valid_single:
            raise ValueError(f"Indicator must be one of: {valid_single} (or combine with '+', e.g., 'macd+kdj')")
        return indicator_lower

    @field_validator('interval')
    @classmethod
    def validate_interval(cls, v):
        valid_intervals = ['1d', '1wk', '1mo']
        if v not in valid_intervals:
            raise ValueError(f"Interval must be one of: {valid_intervals}")
        return v

    @field_validator('market_cap')
    @classmethod
    def validate_market_cap(cls, v):
        if v is None:
            return v
        valid_caps = ['mega_cap', 'large_cap', 'mid_cap', 'small_cap', 'micro_cap', 'all']
        for cap in v:
            if cap not in valid_caps:
                raise ValueError(f"Market cap must be one of: {valid_caps}")
        return v

    @model_validator(mode='after')
    def validate_trading_dates(self):
        if self.trading_start_date >= self.trading_end_date:
            raise ValueError("trading_start_date must be before trading_end_date")
        # Check that trading period starts after all selection periods end
        for period in self.selection_periods:
            if self.trading_start_date < period.end_date:
                raise ValueError(
                    f"trading_start_date ({self.trading_start_date}) must be after "
                    f"all selection period end dates (period '{period.label or 'unnamed'}' ends {period.end_date})"
                )
        return self

