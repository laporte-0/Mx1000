"""
Mx1000 - Advanced Signal Generator (v2)
Combines technical analysis + AI + regime + sentiment + multi-timeframe
into actionable trading signals with risk-aware sizing.

Weight Distribution (v2):
1. Trend Analysis (SMA, EMA, ADX)                  → 15%
2. Momentum (RSI, MACD, Stochastic)                → 15%
3. Volatility (Bollinger Bands, ATR)                → 10%
4. Volume Confirmation (OBV, volume ratio)          → 5%
5. AI Ensemble Prediction                           → 20%
6. Market Regime                                    → 15%
7. Sentiment (Fear & Greed)                         → 10%
8. Multi-Timeframe Confluence                       → 10%
"""

import pandas as pd
import numpy as np
from typing import Optional, List, Dict
from loguru import logger

from src.data.models import (
    TechnicalIndicators,
    TradingSignal,
    SignalType,
    PredictionResult,
)
from src.analysis.regime import MarketRegime
from src.analysis.sentiment import SentimentData
from config.settings import get_settings


class SignalGeneratorV2:
    """
    v2 signal generator with regime-awareness and sentiment integration.

    Key improvements over v1:
    - Regime-adaptive: adjusts thresholds based on market state
    - Sentiment-aware: factors in Fear & Greed Index
    - MTF confluence: strengthens signals that agree across timeframes
    - Risk-adjusted: outputs risk level alongside signal
    """

    WEIGHTS = {
        "trend": 0.15,
        "momentum": 0.15,
        "volatility": 0.10,
        "volume": 0.05,
        "ai": 0.20,
        "regime": 0.15,
        "sentiment": 0.10,
        "mtf": 0.10,
    }

    def generate_signal(
        self,
        df: pd.DataFrame,
        indicators: TechnicalIndicators,
        prediction: Optional[PredictionResult] = None,
        regime: Optional[MarketRegime] = None,
        regime_details: Optional[Dict] = None,
        sentiment: Optional[SentimentData] = None,
        mtf_result: Optional[Dict] = None,
        pair: str = "",
        timeframe: str = "",
    ) -> TradingSignal:
        """
        Generate an advanced trading signal from all available data sources.

        Args:
            df: OHLCV DataFrame with indicators
            indicators: Latest computed indicators
            prediction: AI ensemble prediction
            regime: Current market regime
            regime_details: Regime detector details dict
            sentiment: Sentiment analysis data
            mtf_result: Multi-timeframe analysis result
            pair: Trading pair
            timeframe: Candle timeframe

        Returns:
            TradingSignal with comprehensive reasoning
        """
        settings = get_settings()
        reasons = []
        scores = {}

        current_price = df["close"].iloc[-1]

        # === 1. Trend Score ===
        scores["trend"], trend_reasons = self._score_trend(df, indicators, current_price)
        reasons.extend(trend_reasons)

        # === 2. Momentum Score ===
        scores["momentum"], momentum_reasons = self._score_momentum(indicators)
        reasons.extend(momentum_reasons)

        # === 3. Volatility Score ===
        scores["volatility"], vol_reasons = self._score_volatility(indicators, current_price)
        reasons.extend(vol_reasons)

        # === 4. Volume Score ===
        scores["volume"], volume_reasons = self._score_volume(df)
        reasons.extend(volume_reasons)

        # === 5. AI Prediction Score ===
        if prediction:
            scores["ai"], ai_reasons = self._score_ai(prediction)
            reasons.extend(ai_reasons)
        else:
            scores["ai"] = 0.0

        # === 6. Regime Score ===
        scores["regime"], regime_reasons = self._score_regime(regime)
        reasons.extend(regime_reasons)

        # === 7. Sentiment Score ===
        if sentiment:
            scores["sentiment"], sentiment_reasons = self._score_sentiment(sentiment)
            reasons.extend(sentiment_reasons)
        else:
            scores["sentiment"] = 0.0

        # === 8. Multi-Timeframe Confluence Score ===
        if mtf_result:
            scores["mtf"], mtf_reasons = self._score_mtf(mtf_result)
            reasons.extend(mtf_reasons)
        else:
            scores["mtf"] = 0.0

        # === Weighted Final Score ===
        final_score = sum(
            scores.get(category, 0) * self.WEIGHTS[category]
            for category in self.WEIGHTS
        )

        # === Regime-Adaptive Thresholds ===
        # In dangerous regimes, require stronger signals to act
        thresholds = self._adaptive_thresholds(regime)

        # === Determine Signal Type ===
        signal_type = self._score_to_signal(final_score, thresholds)

        # === Compute Entry, SL, TP ===
        atr = indicators.atr_14 or (current_price * 0.02)

        # Tighter stops in high volatility, wider in low vol
        sl_multiplier = 2.0
        tp_multiplier = 3.5
        if regime == MarketRegime.HIGH_VOLATILITY:
            sl_multiplier = 2.5
            tp_multiplier = 4.0
        elif regime == MarketRegime.RANGING:
            sl_multiplier = 1.5
            tp_multiplier = 2.5

        if signal_type in (SignalType.BUY, SignalType.STRONG_BUY):
            entry = current_price
            stop_loss = round(entry - (atr * sl_multiplier), 2)
            take_profit = round(entry + (atr * tp_multiplier), 2)
        elif signal_type in (SignalType.SELL, SignalType.STRONG_SELL):
            entry = current_price
            stop_loss = round(entry + (atr * sl_multiplier), 2)
            take_profit = round(entry - (atr * tp_multiplier), 2)
        else:
            entry = current_price
            stop_loss = None
            take_profit = None

        confidence = min(abs(final_score), 1.0)

        # Score breakdown header
        score_summary = " | ".join(f"{cat}: {s:+.2f}" for cat, s in scores.items())
        reasons.insert(0, f"Scores → {score_summary}")
        reasons.insert(1, f"Weighted score: {final_score:+.3f}")
        if regime:
            reasons.insert(2, f"Market regime: {regime.value}")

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
            f"v2 Signal for {pair}: {signal_type.value} "
            f"(confidence: {confidence:.2%}, score: {final_score:+.3f})"
        )
        return signal

    # ==========================================================
    #  SCORING FUNCTIONS (same signature pattern for consistency)
    # ==========================================================

    def _score_trend(self, df, ind, price) -> tuple:
        """Score trend indicators."""
        score = 0.0
        reasons = []

        if ind.sma_20 and ind.sma_50:
            if price > ind.sma_20 > ind.sma_50:
                score += 0.4
                reasons.append("Bullish alignment: Price > SMA20 > SMA50")
            elif price < ind.sma_20 < ind.sma_50:
                score -= 0.4
                reasons.append("Bearish alignment: Price < SMA20 < SMA50")
            elif price > ind.sma_20:
                score += 0.15
            else:
                score -= 0.15

        if ind.sma_200:
            if price > ind.sma_200:
                score += 0.2
                reasons.append("Above SMA200 (long-term bullish)")
            else:
                score -= 0.2
                reasons.append("Below SMA200 (long-term bearish)")

        if ind.ema_12 and ind.ema_26:
            if ind.ema_12 > ind.ema_26:
                score += 0.2
            else:
                score -= 0.2

        if "adx" in df.columns:
            adx_val = df["adx"].iloc[-1]
            if not np.isnan(adx_val):
                if adx_val > 25:
                    score *= 1.2
                else:
                    score *= 0.7

        return max(-1, min(1, score)), reasons

    def _score_momentum(self, ind) -> tuple:
        """Score momentum indicators."""
        score = 0.0
        reasons = []

        if ind.rsi_14 is not None:
            if ind.rsi_14 < 30:
                score += 0.4
                reasons.append(f"RSI oversold ({ind.rsi_14:.1f})")
            elif ind.rsi_14 > 70:
                score -= 0.4
                reasons.append(f"RSI overbought ({ind.rsi_14:.1f})")
            elif ind.rsi_14 < 45:
                score += 0.1
            elif ind.rsi_14 > 55:
                score -= 0.1

        if ind.macd is not None and ind.macd_signal is not None:
            if ind.macd > ind.macd_signal:
                score += 0.3
                reasons.append("MACD bullish crossover")
            else:
                score -= 0.3

            if ind.macd_histogram:
                score += 0.1 if ind.macd_histogram > 0 else -0.1

        if ind.stoch_k is not None:
            if ind.stoch_k < 20:
                score += 0.2
            elif ind.stoch_k > 80:
                score -= 0.2

        return max(-1, min(1, score)), reasons

    def _score_volatility(self, ind, price) -> tuple:
        """Score Bollinger Band position."""
        score = 0.0
        reasons = []

        if ind.bb_upper and ind.bb_lower and ind.bb_middle:
            bb_range = ind.bb_upper - ind.bb_lower
            if bb_range > 0:
                position = (price - ind.bb_lower) / bb_range
                if position > 0.9:
                    score -= 0.5
                    reasons.append(f"Near upper BB ({position:.0%}) — stretched")
                elif position < 0.1:
                    score += 0.5
                    reasons.append(f"Near lower BB ({position:.0%}) — bounce zone")
                elif position > 0.7:
                    score -= 0.2
                elif position < 0.3:
                    score += 0.2

                band_width = bb_range / ind.bb_middle if ind.bb_middle else 0
                if band_width < 0.02:
                    reasons.append("BB squeeze — breakout imminent")

        return max(-1, min(1, score)), reasons

    def _score_volume(self, df) -> tuple:
        """Score volume dynamics."""
        score = 0.0
        reasons = []

        if "volume" in df.columns and len(df) > 10:
            vol_avg = df["volume"].rolling(10).mean().iloc[-1]
            current_vol = df["volume"].iloc[-1]
            price_change = df["close"].iloc[-1] - df["close"].iloc[-2]

            if vol_avg > 0:
                vol_ratio = current_vol / vol_avg
                if vol_ratio > 2.0:
                    score += 0.5 if price_change > 0 else -0.5
                    reasons.append(f"High volume ({vol_ratio:.1f}x) confirming move")
                elif vol_ratio > 1.3:
                    score += 0.2 if price_change > 0 else -0.2
                elif vol_ratio < 0.5:
                    reasons.append("Low volume — weak conviction")

        if "obv" in df.columns and len(df) > 5:
            obv_trend = df["obv"].iloc[-1] - df["obv"].iloc[-5]
            score += 0.15 if obv_trend > 0 else -0.15

        return max(-1, min(1, score)), reasons

    def _score_ai(self, prediction) -> tuple:
        """Score AI ensemble prediction."""
        score = 0.0
        reasons = []

        if prediction.predicted_direction == "UP":
            score = prediction.confidence
            reasons.append(f"AI → UP ({prediction.confidence:.1%} confidence)")
        elif prediction.predicted_direction == "DOWN":
            score = -prediction.confidence
            reasons.append(f"AI → DOWN ({prediction.confidence:.1%} confidence)")
        else:
            reasons.append("AI → uncertain (models disagree)")

        return max(-1, min(1, score)), reasons

    def _score_regime(self, regime: Optional[MarketRegime]) -> tuple:
        """Score based on market regime."""
        if regime is None:
            return 0.0, []

        scores = {
            MarketRegime.STRONG_UPTREND: 0.8,
            MarketRegime.UPTREND: 0.4,
            MarketRegime.RANGING: 0.0,
            MarketRegime.DOWNTREND: -0.4,
            MarketRegime.STRONG_DOWNTREND: -0.8,
            MarketRegime.HIGH_VOLATILITY: -0.3,
        }
        score = scores.get(regime, 0)
        reasons = [f"Regime: {regime.value} (score: {score:+.1f})"]
        return score, reasons

    def _score_sentiment(self, sentiment: SentimentData) -> tuple:
        """
        Score sentiment — but CONTRARIAN for extremes.
        Extreme greed = bearish signal (market likely topped)
        Extreme fear = bullish signal (market likely bottomed)
        """
        score = 0.0
        reasons = []

        fg = sentiment.fear_greed_value

        # Contrarian at extremes, follow at moderate levels
        if fg <= 20:
            score = 0.6  # Extreme fear → buy
            reasons.append(f"Extreme Fear ({fg}) — contrarian buy signal")
        elif fg <= 35:
            score = 0.3  # Fear → mild bullish
            reasons.append(f"Fear ({fg}) — potential opportunity")
        elif fg >= 80:
            score = -0.6  # Extreme greed → sell
            reasons.append(f"Extreme Greed ({fg}) — contrarian sell signal")
        elif fg >= 65:
            score = -0.3  # Greed → mild bearish
            reasons.append(f"Greed ({fg}) — caution advised")
        else:
            score = sentiment.sentiment_score * 0.2  # Slight trend-following
            reasons.append(f"Neutral sentiment ({fg})")

        return max(-1, min(1, score)), reasons

    def _score_mtf(self, mtf_result: Dict) -> tuple:
        """Score multi-timeframe confluence."""
        score = 0.0
        reasons = []

        overall = mtf_result.get("overall_score", 0)
        confluence = mtf_result.get("confluence_score", 0)
        recommendation = mtf_result.get("recommendation", "HOLD")

        # Weight by confluence: strong agreement = bigger score
        score = overall * confluence

        if confluence >= 0.75:
            reasons.append(
                f"Strong MTF confluence ({confluence:.0%}) — {recommendation}"
            )
        elif confluence >= 0.5:
            reasons.append(f"Moderate MTF confluence ({confluence:.0%})")
        else:
            reasons.append("Weak MTF confluence — timeframes disagree")
            score *= 0.5  # Reduce impact when disagreeing

        if not mtf_result.get("higher_tf_aligned", True):
            reasons.append("Warning: higher TFs don't support this direction")
            score *= 0.7

        return max(-1, min(1, score)), reasons

    def _adaptive_thresholds(self, regime: Optional[MarketRegime]) -> Dict:
        """
        Adjust signal thresholds based on regime.
        In dangerous markets, require stronger scores to buy.
        """
        default = {
            "strong_buy": 0.5,
            "buy": 0.2,
            "sell": -0.2,
            "strong_sell": -0.5,
        }

        if regime in (MarketRegime.STRONG_DOWNTREND, MarketRegime.HIGH_VOLATILITY):
            return {
                "strong_buy": 0.7,   # Need very strong signal to buy in crisis
                "buy": 0.4,
                "sell": -0.15,        # Easier to sell
                "strong_sell": -0.3,
            }
        elif regime == MarketRegime.DOWNTREND:
            return {
                "strong_buy": 0.6,
                "buy": 0.3,
                "sell": -0.15,
                "strong_sell": -0.4,
            }
        elif regime == MarketRegime.RANGING:
            return {
                "strong_buy": 0.55,
                "buy": 0.25,
                "sell": -0.25,
                "strong_sell": -0.55,
            }

        return default

    def _score_to_signal(self, score: float, thresholds: Dict) -> SignalType:
        """Convert score to signal type using adaptive thresholds."""
        if score >= thresholds["strong_buy"]:
            return SignalType.STRONG_BUY
        elif score >= thresholds["buy"]:
            return SignalType.BUY
        elif score <= thresholds["strong_sell"]:
            return SignalType.STRONG_SELL
        elif score <= thresholds["sell"]:
            return SignalType.SELL
        return SignalType.HOLD
