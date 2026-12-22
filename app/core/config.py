from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings - lightweight version without database."""
    
    # API Settings
    api_v1_str: str = "/api/v1"
    project_name: str = "Stock API V2"
    
    # Trading defaults
    initial_balance: float = 10000.0
    commission_rate: float = 0.001  # 0.1% per trade
    
    # Rate limiting for stock fetching
    rate_limit_delay: float = 0.1  # 100ms between requests
    max_workers: int = 20
    batch_size: int = 50

    # Feature flags (set in .env or the environment, e.g. ENABLE_EXPERIMENTAL_INDICATORS=true)
    # RSI and "+" confirmation modes (e.g. "macd+kdj"). Off by default: in the
    # 2022-2026 backtests (backtest_round2.py, backtest_sp500_pit.py) every
    # RSI and confirmation strategy trailed SPY, and the confirmation modes
    # sat in cash most quarters. MACD and KDJ are unaffected.
    enable_experimental_indicators: bool = False
    
    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()

