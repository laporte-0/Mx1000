"""
Mx1000 - Technical Analysis Engine
Computes all major technical indicators on OHLCV data.
This is the foundation for generating trading signals and AI features.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
from loguru import logger

from src.data.models import TechnicalIndicators


class TechnicalAnalyzer:
    """
    Computes technical indicators on price data.
    
    Indicators computed:
    - Trend: SMA, EMA, MACD
    - Momentum: RSI, Stochastic, Williams %R
    - Volatility: Bollinger Bands, ATR
    - Volume: OBV, VWAP
    - Custom: Support/Resistance levels, trend strength
    """

    def __init__(self):
        logger.info("Technical Analyzer initialized")

    # =============================================
    #  TREND INDICATORS
    # =============================================

    @staticmethod
    def sma(series: pd.Series, period: int) -> pd.Series:
        """Simple Moving Average."""
        return series.rolling(window=period).mean()

    @staticmethod
    def ema(series: pd.Series, period: int) -> pd.Series:
        """Exponential Moving Average."""
        return series.ewm(span=period, adjust=False).mean()

    @staticmethod
    def macd(
        close: pd.Series,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9,
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        MACD (Moving Average Convergence Divergence).
        
        Returns: (macd_line, signal_line, histogram)
        """
        ema_fast = close.ewm(span=fast, adjust=False).mean()
        ema_slow = close.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram

    # =============================================
    #  MOMENTUM INDICATORS
    # =============================================

    @staticmethod
    def rsi(close: pd.Series, period: int = 14) -> pd.Series:
        """
        Relative Strength Index.
        
        RSI > 70 = overbought (potential sell)
        RSI < 30 = oversold (potential buy)
        """
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    @staticmethod
    def stochastic(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        k_period: int = 14,
        d_period: int = 3,
    ) -> Tuple[pd.Series, pd.Series]:
        """
        Stochastic Oscillator (%K and %D).
        
        %K > 80 = overbought, %K < 20 = oversold
        """
        lowest_low = low.rolling(window=k_period).min()
        highest_high = high.rolling(window=k_period).max()

        stoch_k = 100 * (close - lowest_low) / (highest_high - lowest_low)
        stoch_d = stoch_k.rolling(window=d_period).mean()
        return stoch_k, stoch_d

    @staticmethod
    def williams_r(
        high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
    ) -> pd.Series:
        """Williams %R — momentum indicator (-100 to 0)."""
        highest_high = high.rolling(window=period).max()
        lowest_low = low.rolling(window=period).min()
        return -100 * (highest_high - close) / (highest_high - lowest_low)

    # =============================================
    #  VOLATILITY INDICATORS
    # =============================================

    @staticmethod
    def bollinger_bands(
        close: pd.Series, period: int = 20, std_dev: float = 2.0
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Bollinger Bands.
        
        Price near upper band = expensive (potential sell)
        Price near lower band = cheap (potential buy)
        
        Returns: (upper, middle, lower)
        """
        middle = close.rolling(window=period).mean()
        std = close.rolling(window=period).std()
        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)
        return upper, middle, lower

    @staticmethod
    def atr(
        high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
    ) -> pd.Series:
        """Average True Range — measures volatility."""
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(window=period).mean()

    # =============================================
    #  VOLUME INDICATORS
    # =============================================

    @staticmethod
    def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
        """On-Balance Volume — tracks volume flow."""
        direction = np.sign(close.diff())
        return (volume * direction).cumsum()

    @staticmethod
    def vwap(
        high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series
    ) -> pd.Series:
        """Volume Weighted Average Price."""
        typical_price = (high + low + close) / 3
        cumulative_tp_vol = (typical_price * volume).cumsum()
        cumulative_vol = volume.cumsum()
        return cumulative_tp_vol / cumulative_vol

    # =============================================
    #  SUPPORT & RESISTANCE
    # =============================================

    @staticmethod
    def support_resistance(
        df: pd.DataFrame, window: int = 20, num_levels: int = 3
    ) -> Dict[str, list]:
        """
        Identify support and resistance levels using local min/max.
        
        Returns: {"support": [...], "resistance": [...]}
        """
        highs = df["high"].rolling(window=window, center=True).max()
        lows = df["low"].rolling(window=window, center=True).min()

        # Find where the rolling max equals the actual high (local peaks)
        resistance_mask = df["high"] == highs
        support_mask = df["low"] == lows

        resistance_levels = sorted(
            df["high"][resistance_mask].unique(), reverse=True
        )[:num_levels]
        support_levels = sorted(df["low"][support_mask].unique())[:num_levels]

        return {
            "support": [round(s, 2) for s in support_levels],
            "resistance": [round(r, 2) for r in resistance_levels],
        }

    # =============================================
    #  TREND STRENGTH
    # =============================================

    @staticmethod
    def adx(
        high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
    ) -> pd.Series:
        """
        Average Directional Index — measures trend strength.
        ADX > 25 = strong trend, ADX < 20 = weak/ranging
        """
        plus_dm = high.diff()
        minus_dm = -low.diff()

        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)

        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        atr = tr.rolling(window=period).mean()
        plus_di = 100 * (plus_dm.rolling(window=period).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(window=period).mean() / atr)

        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        adx = dx.rolling(window=period).mean()
        return adx

    # =============================================
    #  COMPUTE ALL INDICATORS
    # =============================================

    def compute_all(
        self, df: pd.DataFrame, pair: str = "", timeframe: str = ""
    ) -> Tuple[pd.DataFrame, TechnicalIndicators]:
        """
        Compute ALL technical indicators on an OHLCV DataFrame.
        
        Args:
            df: DataFrame with columns [open, high, low, close, volume]
            pair: Trading pair name (for the result model)
            timeframe: Timeframe string
            
        Returns:
            Tuple of (enriched_df, TechnicalIndicators for the latest candle)
        """
        logger.info(f"Computing indicators for {pair} ({timeframe})")

        close = df["close"]
        high = df["high"]
        low = df["low"]
        volume = df["volume"]

        # --- Trend ---
        df["sma_20"] = self.sma(close, 20)
        df["sma_50"] = self.sma(close, 50)
        df["sma_200"] = self.sma(close, 200)
        df["ema_12"] = self.ema(close, 12)
        df["ema_26"] = self.ema(close, 26)

        # --- MACD ---
        df["macd"], df["macd_signal"], df["macd_histogram"] = self.macd(close)

        # --- Momentum ---
        df["rsi_14"] = self.rsi(close, 14)
        df["stoch_k"], df["stoch_d"] = self.stochastic(high, low, close)
        df["williams_r"] = self.williams_r(high, low, close)

        # --- Volatility ---
        df["bb_upper"], df["bb_middle"], df["bb_lower"] = self.bollinger_bands(close)
        df["atr_14"] = self.atr(high, low, close)

        # --- Volume ---
        df["obv"] = self.obv(close, volume)
        df["vwap"] = self.vwap(high, low, close, volume)

        # --- Trend strength ---
        df["adx"] = self.adx(high, low, close)

        # Build the summary model from the latest values
        latest = df.iloc[-1]
        indicators = TechnicalIndicators(
            pair=pair,
            timeframe=timeframe,
            sma_20=self._safe_float(latest.get("sma_20")),
            sma_50=self._safe_float(latest.get("sma_50")),
            sma_200=self._safe_float(latest.get("sma_200")),
            ema_12=self._safe_float(latest.get("ema_12")),
            ema_26=self._safe_float(latest.get("ema_26")),
            rsi_14=self._safe_float(latest.get("rsi_14")),
            macd=self._safe_float(latest.get("macd")),
            macd_signal=self._safe_float(latest.get("macd_signal")),
            macd_histogram=self._safe_float(latest.get("macd_histogram")),
            stoch_k=self._safe_float(latest.get("stoch_k")),
            stoch_d=self._safe_float(latest.get("stoch_d")),
            bb_upper=self._safe_float(latest.get("bb_upper")),
            bb_middle=self._safe_float(latest.get("bb_middle")),
            bb_lower=self._safe_float(latest.get("bb_lower")),
            atr_14=self._safe_float(latest.get("atr_14")),
            obv=self._safe_float(latest.get("obv")),
            vwap=self._safe_float(latest.get("vwap")),
        )

        logger.info(
            f"Indicators computed | RSI: {indicators.rsi_14:.1f} | "
            f"MACD: {indicators.macd:.2f} | "
            f"BB width: {(indicators.bb_upper - indicators.bb_lower):.2f}"
            if indicators.rsi_14 and indicators.macd and indicators.bb_upper and indicators.bb_lower
            else "Indicators computed (some values are None due to insufficient data)"
        )

        return df, indicators

    @staticmethod
    def _safe_float(value) -> Optional[float]:
        """Convert to float, handling NaN."""
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return None
        return round(float(value), 6)
