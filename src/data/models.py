"""
Mx1000 - Data Models
Pydantic models for structured data across the application.
"""

from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime
from enum import Enum


class SignalType(str, Enum):
    """Trading signal types."""
    STRONG_BUY = "STRONG_BUY"
    BUY = "BUY"
    HOLD = "HOLD"
    SELL = "SELL"
    STRONG_SELL = "STRONG_SELL"


class Candle(BaseModel):
    """Single OHLCV candle."""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


class MarketData(BaseModel):
    """Market data for a trading pair."""
    pair: str
    timeframe: str
    candles: List[Candle]
    fetched_at: datetime = Field(default_factory=datetime.now)


class TickerInfo(BaseModel):
    """Current ticker/price information."""
    pair: str
    price: float
    change_24h: float  # percentage
    high_24h: float
    low_24h: float
    volume_24h: float
    timestamp: datetime = Field(default_factory=datetime.now)


class TechnicalIndicators(BaseModel):
    """Computed technical indicators for a pair."""
    pair: str
    timeframe: str

    # Trend indicators
    sma_20: Optional[float] = None
    sma_50: Optional[float] = None
    sma_200: Optional[float] = None
    ema_12: Optional[float] = None
    ema_26: Optional[float] = None

    # Momentum
    rsi_14: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    macd_histogram: Optional[float] = None
    stoch_k: Optional[float] = None
    stoch_d: Optional[float] = None

    # Volatility
    bb_upper: Optional[float] = None
    bb_middle: Optional[float] = None
    bb_lower: Optional[float] = None
    atr_14: Optional[float] = None

    # Volume
    obv: Optional[float] = None
    vwap: Optional[float] = None

    computed_at: datetime = Field(default_factory=datetime.now)


class TradingSignal(BaseModel):
    """A trading signal/recommendation."""
    pair: str
    timeframe: str
    signal: SignalType
    confidence: float = Field(ge=0.0, le=1.0)
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    reasons: List[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=datetime.now)


class PredictionResult(BaseModel):
    """AI model prediction output."""
    pair: str
    timeframe: str
    predicted_direction: str  # "UP", "DOWN", "SIDEWAYS"
    predicted_change_pct: float
    confidence: float = Field(ge=0.0, le=1.0)
    features_importance: dict = Field(default_factory=dict)
    predicted_at: datetime = Field(default_factory=datetime.now)


class PortfolioHolding(BaseModel):
    """A single holding in the portfolio."""
    asset: str
    amount: float
    avg_buy_price: float
    current_price: Optional[float] = None

    @property
    def current_value(self) -> Optional[float]:
        if self.current_price:
            return self.amount * self.current_price
        return None

    @property
    def pnl_pct(self) -> Optional[float]:
        if self.current_price and self.avg_buy_price > 0:
            return ((self.current_price - self.avg_buy_price) / self.avg_buy_price) * 100
        return None


class PortfolioSummary(BaseModel):
    """Portfolio summary with recommendations."""
    holdings: List[PortfolioHolding]
    total_value_usd: float
    total_pnl_pct: float
    recommendations: List[TradingSignal] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=datetime.now)


class MarketOverview(BaseModel):
    """Full market analysis snapshot."""
    pair: str
    timeframe: str
    ticker: TickerInfo
    indicators: TechnicalIndicators
    signal: TradingSignal
    prediction: Optional[PredictionResult] = None
    analyzed_at: datetime = Field(default_factory=datetime.now)
