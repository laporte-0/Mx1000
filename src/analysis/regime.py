"""
Mx1000 - Market Regime Detector
Identifies the current market state: trending, ranging, volatile, or crash.
This is critical because different strategies work in different regimes.
A buy signal during a crash is very different from one in an uptrend.
"""

import pandas as pd
import numpy as np
from enum import Enum
from typing import Tuple, Dict
from loguru import logger


class MarketRegime(str, Enum):
    """Market regime types."""
    STRONG_UPTREND = "STRONG_UPTREND"
    UPTREND = "UPTREND"
    RANGING = "RANGING"
    DOWNTREND = "DOWNTREND"
    STRONG_DOWNTREND = "STRONG_DOWNTREND"
    HIGH_VOLATILITY = "HIGH_VOLATILITY"


class RegimeDetector:
    """
    Detects the current market regime using multiple methods:
    
    1. ADX + DI lines → Trend strength and direction
    2. SMA slope → Is the average moving up or down?
    3. Volatility ratio → Current vs historical volatility
    4. Price position → Where is price relative to key MAs?
    5. Higher highs / lower lows → Structure analysis
    """

    def detect(self, df: pd.DataFrame) -> Tuple[MarketRegime, Dict]:
        """
        Detect the current market regime.
        
        Args:
            df: OHLCV DataFrame with indicators already computed
            
        Returns:
            Tuple of (MarketRegime, details_dict)
        """
        details = {}

        # --- 1. Trend Strength (ADX) ---
        adx_score = 0
        if "adx" in df.columns:
            adx = df["adx"].iloc[-1]
            details["adx"] = round(adx, 2) if not np.isnan(adx) else None
            if not np.isnan(adx):
                if adx > 40:
                    adx_score = 2  # Very strong trend
                elif adx > 25:
                    adx_score = 1  # Moderate trend
                else:
                    adx_score = 0  # Ranging

        # --- 2. Trend Direction (SMA slopes) ---
        direction_score = 0
        if "sma_50" in df.columns and len(df) > 10:
            sma50_now = df["sma_50"].iloc[-1]
            sma50_prev = df["sma_50"].iloc[-10]
            if not np.isnan(sma50_now) and not np.isnan(sma50_prev) and sma50_prev != 0:
                slope = (sma50_now - sma50_prev) / sma50_prev * 100
                details["sma50_slope_pct"] = round(slope, 4)
                if slope > 1.0:
                    direction_score = 2
                elif slope > 0.2:
                    direction_score = 1
                elif slope < -1.0:
                    direction_score = -2
                elif slope < -0.2:
                    direction_score = -1

        # --- 3. Price vs MAs ---
        ma_score = 0
        close = df["close"].iloc[-1]
        for ma_col in ["sma_20", "sma_50", "sma_200"]:
            if ma_col in df.columns:
                ma_val = df[ma_col].iloc[-1]
                if not np.isnan(ma_val):
                    if close > ma_val:
                        ma_score += 1
                    else:
                        ma_score -= 1
        details["ma_score"] = ma_score  # -3 to +3

        # --- 4. Volatility Regime ---
        vol_score = 0
        if len(df) > 50:
            returns = df["close"].pct_change()
            recent_vol = returns.iloc[-20:].std()
            historical_vol = returns.iloc[-50:].std()
            if historical_vol > 0:
                vol_ratio = recent_vol / historical_vol
                details["volatility_ratio"] = round(vol_ratio, 3)
                if vol_ratio > 1.8:
                    vol_score = 2  # Very high volatility
                elif vol_ratio > 1.3:
                    vol_score = 1  # Elevated volatility
                elif vol_ratio < 0.6:
                    vol_score = -1  # Low volatility / compression

        # --- 5. Higher Highs / Lower Lows ---
        structure_score = 0
        if len(df) > 30:
            recent_highs = df["high"].iloc[-30:].rolling(10).max()
            recent_lows = df["low"].iloc[-30:].rolling(10).min()
            
            # Compare last third vs first third of the window
            if len(recent_highs.dropna()) >= 20:
                hh = recent_highs.iloc[-10:].mean() > recent_highs.iloc[-20:-10].mean()
                hl = recent_lows.iloc[-10:].mean() > recent_lows.iloc[-20:-10].mean()
                ll = recent_lows.iloc[-10:].mean() < recent_lows.iloc[-20:-10].mean()
                lh = recent_highs.iloc[-10:].mean() < recent_highs.iloc[-20:-10].mean()

                if hh and hl:
                    structure_score = 2  # Higher highs + higher lows = uptrend
                elif ll and lh:
                    structure_score = -2  # Lower lows + lower highs = downtrend
                else:
                    structure_score = 0  # Mixed = ranging

        details["structure_score"] = structure_score

        # --- Combine all scores ---
        total = direction_score + ma_score + structure_score
        details["total_direction_score"] = total

        # High volatility overrides
        if vol_score >= 2 and total < -2:
            regime = MarketRegime.HIGH_VOLATILITY
        elif total >= 5:
            regime = MarketRegime.STRONG_UPTREND
        elif total >= 2:
            regime = MarketRegime.UPTREND
        elif total <= -5:
            regime = MarketRegime.STRONG_DOWNTREND
        elif total <= -2:
            regime = MarketRegime.DOWNTREND
        else:
            if adx_score == 0:
                regime = MarketRegime.RANGING
            elif total > 0:
                regime = MarketRegime.UPTREND
            else:
                regime = MarketRegime.DOWNTREND

        details["regime"] = regime.value
        logger.info(f"Market regime: {regime.value} (score: {total})")
        return regime, details

    def get_regime_advice(self, regime: MarketRegime) -> str:
        """Get trading strategy advice for the current regime."""
        advice = {
            MarketRegime.STRONG_UPTREND: (
                "Strong uptrend confirmed. Look for pullback entries on support levels. "
                "Trail stop-losses to lock profit. Avoid shorting."
            ),
            MarketRegime.UPTREND: (
                "Moderate uptrend. Buy signals are more reliable. "
                "Use tight stop-losses and look for momentum confirmations."
            ),
            MarketRegime.RANGING: (
                "Market is ranging/sideways. Buy near support, sell near resistance. "
                "Avoid breakout trades — most will be false breakouts. Reduce position sizes."
            ),
            MarketRegime.DOWNTREND: (
                "Moderate downtrend. Sell signals are more reliable. "
                "Avoid buying unless strong reversal signals appear. Preserve capital."
            ),
            MarketRegime.STRONG_DOWNTREND: (
                "Strong downtrend — capital preservation mode. "
                "Only take very high-confidence trades. Consider staying in stablecoins."
            ),
            MarketRegime.HIGH_VOLATILITY: (
                "Extremely volatile — possible crash or major event. "
                "Reduce all position sizes by 50%. Set wider stop-losses. "
                "Wait for volatility to settle before entering new trades."
            ),
        }
        return advice.get(regime, "Unknown regime")
