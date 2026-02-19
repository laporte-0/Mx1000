"""
Mx1000 - Configuration Settings
Loads environment variables and provides app-wide configuration.
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional
import os


class Settings(BaseSettings):
    """Application settings loaded from .env file."""

    # Exchange API Keys (optional)
    binance_api_key: Optional[str] = Field(default=None, alias="BINANCE_API_KEY")
    binance_secret_key: Optional[str] = Field(default=None, alias="BINANCE_SECRET_KEY")

    # Trading defaults
    default_pair: str = Field(default="BTC/USDT", alias="DEFAULT_PAIR")
    default_timeframe: str = Field(default="1h", alias="DEFAULT_TIMEFRAME")
    history_limit: int = Field(default=500, alias="HISTORY_LIMIT")

    # AI Model
    model_retrain_hours: int = Field(default=24, alias="MODEL_RETRAIN_HOURS")
    prediction_confidence_threshold: float = Field(
        default=0.65, alias="PREDICTION_CONFIDENCE_THRESHOLD"
    )

    # Risk Management
    max_position_size_pct: float = Field(default=10.0, alias="MAX_POSITION_SIZE_PCT")
    stop_loss_pct: float = Field(default=3.0, alias="STOP_LOSS_PCT")
    take_profit_pct: float = Field(default=6.0, alias="TAKE_PROFIT_PCT")

    # API Server
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")

    # Dashboard
    dashboard_port: int = Field(default=8501, alias="DASHBOARD_PORT")

    # Supported timeframes
    @property
    def valid_timeframes(self):
        return ["1m", "5m", "15m", "30m", "1h", "4h", "1d", "1w"]

    # Popular trading pairs
    @property
    def popular_pairs(self):
        return [
            "BTC/USDT", "ETH/USDT", "BNB/USDT", "SOL/USDT",
            "XRP/USDT", "ADA/USDT", "DOGE/USDT", "AVAX/USDT",
            "DOT/USDT", "MATIC/USDT", "LINK/USDT", "UNI/USDT",
        ]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


# Singleton settings instance
_settings = None


def get_settings() -> Settings:
    """Get the application settings (singleton)."""
    global _settings
    if _settings is None:
        # Look for .env in project root
        env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
        if os.path.exists(env_path):
            _settings = Settings(_env_file=env_path)
        else:
            _settings = Settings()
    return _settings
