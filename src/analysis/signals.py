"""
Mx1000 - Trading Signal Generator
Combines technical analysis + AI predictions into actionable trading signals.
Uses a weighted scoring system across multiple indicator categories.
"""

import pandas as pd
import numpy as np
from typing import Optional, List
from loguru import logger

from src.data.models import (
    TechnicalIndicators,
    TradingSignal,
    SignalType,
    PredictionResult,
)
from config.settings import get_settings


class SignalGenerator:
    """
    Generates BUY/SELL/HOLD signals by combining:
    
    1. Trend Analysis (SMA crossovers, price position)     → 25% weight
    2. Momentum (RSI, MACD, Stochastic)                    → 25% weight
    3. Volatility (Bollinger Bands, ATR)                    → 15% weight
    4. Volume Confirmation (OBV, volume ratio)              → 10% weight
    5. AI Prediction (ML model confidence)                  → 25% weight
    
    Each category produces a score from -1 (strong sell) to +1 (strong buy).
    The weighted average determines the final signal.
    """

    WEIGHTS = {
        "trend": 0.25,
        "momentum": 0.25,
        "volatility": 0.15,
        "volume": 0.10,
        "ai": 0.25,
    }

    def generate_signal(
        self,
        df: pd.DataFrame,
        indicators: TechnicalIndicators,
        prediction: Optional[PredictionResult] = None,
        pair: str = "",
        timeframe: str = "",
    ) -> TradingSignal:
        """
        Generate a trading signal from all available data.
        
        Args:
            df: OHLCV DataFrame with indicators
            indicators: Latest computed indicators
            prediction: Optional AI prediction result
            pair: Trading pair
            timeframe: Candle timeframe
            
        Returns:
            TradingSignal with entry, stop-loss, take-profit, and reasoning
        """
        settings = get_settings()
        reasons = []
        scores = {}

        current_price = df["close"].iloc[-1]

        # === 1. Trend Score ===
        trend_score, trend_reasons = self._score_trend(df, indicators, current_price)
        scores["trend"] = trend_score
        reasons.extend(trend_reasons)

        # === 2. Momentum Score ===
        momentum_score, momentum_reasons = self._score_momentum(indicators)
        scores["momentum"] = momentum_score
        reasons.extend(momentum_reasons)

        # === 3. Volatility Score ===
        vol_score, vol_reasons = self._score_volatility(indicators, current_price)
        scores["volatility"] = vol_score
        reasons.extend(vol_reasons)

        # === 4. Volume Score ===
        volume_score, volume_reasons = self._score_volume(df)
        scores["volume"] = volume_score
        reasons.extend(volume_reasons)

        # === 5. AI Prediction Score ===
        if prediction:
            ai_score, ai_reasons = self._score_ai(prediction)
            scores["ai"] = ai_score
            reasons.extend(ai_reasons)
        else:
            scores["ai"] = 0.0  # Neutral if no AI prediction

        # === Weighted Final Score ===
        final_score = sum(
            scores[category] * self.WEIGHTS[category]
            for category in self.WEIGHTS
        )

        # === Determine Signal Type ===
        signal_type = self._score_to_signal(final_score)

        # === Compute Entry, Stop-Loss, Take-Profit ===
        atr = indicators.atr_14 or (current_price * 0.02)  # fallback 2%

        if signal_type in (SignalType.BUY, SignalType.STRONG_BUY):
            entry = current_price
            stop_loss = round(entry - (atr * 1.5), 2)
            take_profit = round(entry + (atr * 3.0), 2)
        elif signal_type in (SignalType.SELL, SignalType.STRONG_SELL):
            entry = current_price
            stop_loss = round(entry + (atr * 1.5), 2)
            take_profit = round(entry - (atr * 3.0), 2)
        else:
            entry = current_price
            stop_loss = None
            take_profit = None

        # Confidence based on how strong the score is
        confidence = min(abs(final_score), 1.0)

        # Add score breakdown to reasons
        score_summary = " | ".join(
            f"{cat.title()}: {s:+.2f}" for cat, s in scores.items()
        )
        reasons.insert(0, f"Score breakdown → {score_summary}")
        reasons.insert(1, f"Final weighted score: {final_score:+.3f}")

        signal = TradingSignal(
            pair=pair,
            timeframe=timeframe,
            signal=signal_type,
            confidence=round(confidence, 4),
            entry_price=round(entry, 2),
            stop_loss=stop_loss,
            take_profit=take_profit,
            reasons=reasons,
        )

        logger.info(
            f"Signal for {pair}: {signal_type.value} "
            f"(confidence: {confidence:.2%}, score: {final_score:+.3f})"
        )
        return signal

    # =============================================
    #  SCORING FUNCTIONS
    # =============================================

    def _score_trend(
        self, df: pd.DataFrame, ind: TechnicalIndicators, price: float
    ) -> tuple:
        """Score trend indicators (-1 to +1)."""
        score = 0.0
        reasons = []

        # SMA position
        if ind.sma_20 and ind.sma_50:
            if price > ind.sma_20 > ind.sma_50:
                score += 0.4
                reasons.append("Bullish: Price > SMA20 > SMA50 (uptrend)")
            elif price < ind.sma_20 < ind.sma_50:
                score -= 0.4
                reasons.append("Bearish: Price < SMA20 < SMA50 (downtrend)")
            elif price > ind.sma_20:
                score += 0.15
                reasons.append("Price above SMA20 (short-term bullish)")
            else:
                score -= 0.15
                reasons.append("Price below SMA20 (short-term bearish)")

        # SMA 200 (long-term trend)
        if ind.sma_200:
            if price > ind.sma_200:
                score += 0.2
                reasons.append("Price above SMA200 (long-term bullish)")
            else:
                score -= 0.2
                reasons.append("Price below SMA200 (long-term bearish)")

        # EMA crossover
        if ind.ema_12 and ind.ema_26:
            if ind.ema_12 > ind.ema_26:
                score += 0.2
                reasons.append("EMA12 > EMA26 (bullish crossover)")
            else:
                score -= 0.2
                reasons.append("EMA12 < EMA26 (bearish crossover)")

        # ADX trend strength
        if "adx" in df.columns:
            adx_val = df["adx"].iloc[-1]
            if not np.isnan(adx_val):
                if adx_val > 25:
                    reasons.append(f"Strong trend (ADX: {adx_val:.1f})")
                    score *= 1.2  # Amplify trend score when trend is strong
                else:
                    reasons.append(f"Weak trend/ranging (ADX: {adx_val:.1f})")
                    score *= 0.7  # Dampen when ranging

        return max(-1, min(1, score)), reasons

    def _score_momentum(self, ind: TechnicalIndicators) -> tuple:
        """Score momentum indicators (-1 to +1)."""
        score = 0.0
        reasons = []

        # RSI
        if ind.rsi_14 is not None:
            if ind.rsi_14 < 30:
                score += 0.4
                reasons.append(f"RSI oversold ({ind.rsi_14:.1f}) — potential buy")
            elif ind.rsi_14 > 70:
                score -= 0.4
                reasons.append(f"RSI overbought ({ind.rsi_14:.1f}) — potential sell")
            elif ind.rsi_14 < 45:
                score += 0.1
                reasons.append(f"RSI slightly bearish ({ind.rsi_14:.1f})")
            elif ind.rsi_14 > 55:
                score -= 0.1
                reasons.append(f"RSI slightly bullish ({ind.rsi_14:.1f})")
            else:
                reasons.append(f"RSI neutral ({ind.rsi_14:.1f})")

        # MACD
        if ind.macd is not None and ind.macd_signal is not None:
            if ind.macd > ind.macd_signal:
                score += 0.3
                reasons.append("MACD above signal line (bullish momentum)")
            else:
                score -= 0.3
                reasons.append("MACD below signal line (bearish momentum)")

            if ind.macd_histogram is not None:
                if ind.macd_histogram > 0:
                    score += 0.1
                else:
                    score -= 0.1

        # Stochastic
        if ind.stoch_k is not None and ind.stoch_d is not None:
            if ind.stoch_k < 20:
                score += 0.2
                reasons.append(f"Stochastic oversold ({ind.stoch_k:.1f})")
            elif ind.stoch_k > 80:
                score -= 0.2
                reasons.append(f"Stochastic overbought ({ind.stoch_k:.1f})")

        return max(-1, min(1, score)), reasons

    def _score_volatility(self, ind: TechnicalIndicators, price: float) -> tuple:
        """Score volatility indicators (-1 to +1)."""
        score = 0.0
        reasons = []

        if ind.bb_upper and ind.bb_lower and ind.bb_middle:
            bb_range = ind.bb_upper - ind.bb_lower
            if bb_range > 0:
                position = (price - ind.bb_lower) / bb_range

                if position > 0.9:
                    score -= 0.5
                    reasons.append(f"Price near upper Bollinger Band ({position:.0%}) — stretched")
                elif position < 0.1:
                    score += 0.5
                    reasons.append(f"Price near lower Bollinger Band ({position:.0%}) — potential bounce")
                elif position > 0.7:
                    score -= 0.2
                    reasons.append(f"Price in upper BB zone ({position:.0%})")
                elif position < 0.3:
                    score += 0.2
                    reasons.append(f"Price in lower BB zone ({position:.0%})")
                else:
                    reasons.append(f"Price in middle BB zone ({position:.0%})")

                # Band squeeze detection (low volatility → breakout incoming)
                band_width = bb_range / ind.bb_middle if ind.bb_middle else 0
                if band_width < 0.02:
                    reasons.append("Bollinger Band squeeze detected — breakout may be imminent")

        return max(-1, min(1, score)), reasons

    def _score_volume(self, df: pd.DataFrame) -> tuple:
        """Score volume indicators (-1 to +1)."""
        score = 0.0
        reasons = []

        if "volume" in df.columns and len(df) > 10:
            vol_avg = df["volume"].rolling(10).mean().iloc[-1]
            current_vol = df["volume"].iloc[-1]
            price_change = df["close"].iloc[-1] - df["close"].iloc[-2]

            if vol_avg > 0:
                vol_ratio = current_vol / vol_avg

                if vol_ratio > 2.0:
                    if price_change > 0:
                        score += 0.5
                        reasons.append(f"High volume on up-move ({vol_ratio:.1f}x avg) — strong buying")
                    else:
                        score -= 0.5
                        reasons.append(f"High volume on down-move ({vol_ratio:.1f}x avg) — strong selling")
                elif vol_ratio > 1.3:
                    if price_change > 0:
                        score += 0.2
                        reasons.append(f"Above-avg volume ({vol_ratio:.1f}x) confirming up-move")
                    else:
                        score -= 0.2
                        reasons.append(f"Above-avg volume ({vol_ratio:.1f}x) confirming down-move")
                elif vol_ratio < 0.5:
                    reasons.append(f"Low volume ({vol_ratio:.1f}x avg) — weak conviction")

        # OBV trend
        if "obv" in df.columns and len(df) > 5:
            obv_trend = df["obv"].iloc[-1] - df["obv"].iloc[-5]
            if obv_trend > 0:
                score += 0.15
                reasons.append("OBV trending up (accumulation)")
            else:
                score -= 0.15
                reasons.append("OBV trending down (distribution)")

        return max(-1, min(1, score)), reasons

    def _score_ai(self, prediction: PredictionResult) -> tuple:
        """Score the AI prediction (-1 to +1)."""
        score = 0.0
        reasons = []

        if prediction.predicted_direction == "UP":
            score = prediction.confidence
            reasons.append(
                f"AI predicts UP with {prediction.confidence:.1%} confidence"
            )
        elif prediction.predicted_direction == "DOWN":
            score = -prediction.confidence
            reasons.append(
                f"AI predicts DOWN with {prediction.confidence:.1%} confidence"
            )
        else:
            reasons.append("AI prediction: sideways/uncertain")

        return max(-1, min(1, score)), reasons

    def _score_to_signal(self, score: float) -> SignalType:
        """Convert a weighted score to a signal type."""
        if score >= 0.5:
            return SignalType.STRONG_BUY
        elif score >= 0.2:
            return SignalType.BUY
        elif score <= -0.5:
            return SignalType.STRONG_SELL
        elif score <= -0.2:
            return SignalType.SELL
        else:
            return SignalType.HOLD
