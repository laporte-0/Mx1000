"""
Mx1000 - Multi-Timeframe Analysis
Combines signals from multiple timeframes for stronger confirmation.

The principle: a signal that agrees across 15m, 1h, 4h, and 1d is much
more reliable than a signal on a single timeframe.

Higher timeframes set the direction (trend), lower timeframes fine-tune the entry.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from loguru import logger

from src.data.fetcher import MarketFetcher
from src.analysis.technical import TechnicalAnalyzer
from src.data.models import TechnicalIndicators


class TimeframeSignal:
    """Signal computed for a single timeframe."""

    def __init__(
        self,
        timeframe: str,
        trend: float,       # -1 to +1
        momentum: float,    # -1 to +1
        volatility: float,  # 0 to 1 (0 = calm, 1 = extreme)
        volume_confirmation: bool,
        key_levels: Dict,
    ):
        self.timeframe = timeframe
        self.trend = trend
        self.momentum = momentum
        self.volatility = volatility
        self.volume_confirmation = volume_confirmation
        self.key_levels = key_levels

    @property
    def direction(self) -> str:
        combined = self.trend * 0.6 + self.momentum * 0.4
        if combined > 0.15:
            return "BULLISH"
        elif combined < -0.15:
            return "BEARISH"
        return "NEUTRAL"


# Timeframe dominance weights — higher TFs override lower TFs
TIMEFRAME_WEIGHTS = {
    "15m": 0.10,
    "30m": 0.12,
    "1h": 0.20,
    "4h": 0.28,
    "1d": 0.30,
}


class MultiTimeframeAnalyzer:
    """
    Analyzes a pair across multiple timeframes and produces a confluence score.

    Rules:
    - Higher TF sets the bias (4h/1d = directional filter)
    - Lower TF refines the entry (15m/1h = timing)
    - Agreement across TFs = high-confidence signal
    - Disagreement = stay out / reduce position size
    """

    # Default timeframes to analyze (from lowest to highest)
    DEFAULT_TIMEFRAMES = ["15m", "1h", "4h", "1d"]

    def __init__(self, fetcher: MarketFetcher):
        self.fetcher = fetcher
        self.analyzer = TechnicalAnalyzer()

    def analyze(
        self,
        pair: str,
        timeframes: Optional[List[str]] = None,
        candles_per_tf: int = 200,
    ) -> Dict:
        """
        Run multi-timeframe analysis.

        Args:
            pair: Trading pair
            timeframes: List of timeframes to analyze (default: 15m, 1h, 4h, 1d)
            candles_per_tf: Candles to fetch per timeframe

        Returns:
            Dict with per-TF signals, confluence score, and recommendation
        """
        timeframes = timeframes or self.DEFAULT_TIMEFRAMES
        logger.info(f"Multi-TF analysis for {pair} across {timeframes}")

        tf_signals: Dict[str, TimeframeSignal] = {}

        for tf in timeframes:
            try:
                df = self.fetcher.fetch_ohlcv(pair, tf, candles_per_tf)
                df, indicators = self.analyzer.compute_all(df, pair, tf)
                signal = self._analyze_single_tf(df, indicators, tf)
                tf_signals[tf] = signal
                logger.info(
                    f"  {tf}: trend={signal.trend:+.2f}, "
                    f"momentum={signal.momentum:+.2f}, "
                    f"direction={signal.direction}"
                )
            except Exception as e:
                logger.warning(f"  {tf}: Failed — {e}")

        if not tf_signals:
            return {
                "error": "No timeframes could be analyzed",
                "confluence_score": 0,
                "recommendation": "HOLD",
            }

        # Compute confluence
        result = self._compute_confluence(tf_signals)
        result["pair"] = pair
        result["timeframes_analyzed"] = list(tf_signals.keys())

        return result

    def _analyze_single_tf(
        self, df: pd.DataFrame, indicators: TechnicalIndicators, timeframe: str
    ) -> TimeframeSignal:
        """Analyze a single timeframe and return a TimeframeSignal."""
        close = df["close"].iloc[-1]

        # --- Trend Score ---
        trend = 0.0

        # SMA alignment
        if indicators.sma_20 and indicators.sma_50:
            if close > indicators.sma_20 > indicators.sma_50:
                trend += 0.4
            elif close < indicators.sma_20 < indicators.sma_50:
                trend -= 0.4
            elif close > indicators.sma_20:
                trend += 0.15
            else:
                trend -= 0.15

        if indicators.sma_200:
            if close > indicators.sma_200:
                trend += 0.25
            else:
                trend -= 0.25

        # EMA crossover
        if indicators.ema_12 and indicators.ema_26:
            if indicators.ema_12 > indicators.ema_26:
                trend += 0.2
            else:
                trend -= 0.2

        # ADX amplification
        if "adx" in df.columns:
            adx_val = df["adx"].iloc[-1]
            if not np.isnan(adx_val) and adx_val > 25:
                trend *= 1.3  # Stronger trend = amplify

        trend = max(-1.0, min(1.0, trend))

        # --- Momentum Score ---
        momentum = 0.0

        if indicators.rsi_14 is not None:
            if indicators.rsi_14 < 30:
                momentum += 0.4
            elif indicators.rsi_14 > 70:
                momentum -= 0.4
            elif indicators.rsi_14 < 45:
                momentum += 0.1
            elif indicators.rsi_14 > 55:
                momentum -= 0.1

        if indicators.macd is not None and indicators.macd_signal is not None:
            if indicators.macd > indicators.macd_signal:
                momentum += 0.3
            else:
                momentum -= 0.3

        if indicators.stoch_k is not None:
            if indicators.stoch_k < 20:
                momentum += 0.2
            elif indicators.stoch_k > 80:
                momentum -= 0.2

        momentum = max(-1.0, min(1.0, momentum))

        # --- Volatility ---
        volatility = 0.0
        if len(df) > 20:
            returns = df["close"].pct_change()
            current_vol = returns.iloc[-10:].std()
            avg_vol = returns.std()
            if avg_vol > 0:
                volatility = min(1.0, current_vol / avg_vol)

        # --- Volume Confirmation ---
        vol_confirm = False
        if len(df) > 10:
            vol_avg = df["volume"].rolling(10).mean().iloc[-1]
            if vol_avg > 0 and df["volume"].iloc[-1] > vol_avg * 1.2:
                vol_confirm = True

        # --- Key Levels ---
        levels = self.analyzer.support_resistance(df)

        return TimeframeSignal(
            timeframe=timeframe,
            trend=trend,
            momentum=momentum,
            volatility=volatility,
            volume_confirmation=vol_confirm,
            key_levels=levels,
        )

    def _compute_confluence(self, tf_signals: Dict[str, TimeframeSignal]) -> Dict:
        """
        Compute the multi-timeframe confluence score.

        Confluence = how much the timeframes agree with each other.
        """
        # Weighted direction scores
        weighted_trend = 0.0
        weighted_momentum = 0.0
        total_weight = 0.0
        directions = []
        tf_details = {}

        for tf, signal in tf_signals.items():
            weight = TIMEFRAME_WEIGHTS.get(tf, 0.15)
            weighted_trend += signal.trend * weight
            weighted_momentum += signal.momentum * weight
            total_weight += weight
            directions.append(signal.direction)

            tf_details[tf] = {
                "trend": round(signal.trend, 3),
                "momentum": round(signal.momentum, 3),
                "direction": signal.direction,
                "volatility": round(signal.volatility, 3),
                "volume_confirmed": signal.volume_confirmation,
                "support": signal.key_levels.get("support", []),
                "resistance": signal.key_levels.get("resistance", []),
            }

        if total_weight > 0:
            weighted_trend /= total_weight
            weighted_momentum /= total_weight

        # Overall score (-1 to +1)
        overall_score = weighted_trend * 0.6 + weighted_momentum * 0.4

        # Confluence: how many TFs agree?
        bullish_count = sum(1 for d in directions if d == "BULLISH")
        bearish_count = sum(1 for d in directions if d == "BEARISH")
        total_count = len(directions)

        if total_count > 0:
            agreement_ratio = max(bullish_count, bearish_count) / total_count
        else:
            agreement_ratio = 0

        # Confluence score (0 to 1): how aligned are the timeframes?
        confluence_score = agreement_ratio

        # Higher TF bias check — if 4h and 1d disagree with 15m/1h, reduce confidence
        higher_tf_direction = None
        for tf in ["1d", "4h"]:
            if tf in tf_signals:
                higher_tf_direction = tf_signals[tf].direction
                break

        higher_tf_aligned = True
        if higher_tf_direction and higher_tf_direction != "NEUTRAL":
            for tf in ["15m", "1h"]:
                if tf in tf_signals:
                    if tf_signals[tf].direction not in [higher_tf_direction, "NEUTRAL"]:
                        higher_tf_aligned = False
                        confluence_score *= 0.6  # Penalty for disagreement

        # Recommendation
        if overall_score > 0.2 and confluence_score >= 0.6:
            recommendation = "BUY"
        elif overall_score > 0.4 and confluence_score >= 0.75:
            recommendation = "STRONG_BUY"
        elif overall_score < -0.2 and confluence_score >= 0.6:
            recommendation = "SELL"
        elif overall_score < -0.4 and confluence_score >= 0.75:
            recommendation = "STRONG_SELL"
        else:
            recommendation = "HOLD"

        # Generate reasoning
        reasons = []
        if confluence_score >= 0.75:
            reasons.append(
                f"Strong confluence: {max(bullish_count, bearish_count)}/{total_count} "
                f"timeframes agree"
            )
        elif confluence_score >= 0.5:
            reasons.append(
                f"Moderate confluence: {max(bullish_count, bearish_count)}/{total_count} "
                f"timeframes agree"
            )
        else:
            reasons.append(
                f"Weak confluence: timeframes are conflicting — caution advised"
            )

        if not higher_tf_aligned:
            reasons.append(
                "Warning: Higher timeframes disagree with lower timeframes"
            )

        if higher_tf_direction:
            reasons.append(f"Higher TF bias: {higher_tf_direction}")

        return {
            "tf_details": tf_details,
            "weighted_trend": round(weighted_trend, 4),
            "weighted_momentum": round(weighted_momentum, 4),
            "overall_score": round(overall_score, 4),
            "confluence_score": round(confluence_score, 4),
            "bullish_count": bullish_count,
            "bearish_count": bearish_count,
            "neutral_count": total_count - bullish_count - bearish_count,
            "higher_tf_aligned": higher_tf_aligned,
            "recommendation": recommendation,
            "reasons": reasons,
        }

    def get_mtf_features(self, pair: str) -> Dict[str, float]:
        """
        Get multi-timeframe analysis as features for the ML model.

        Returns:
            Dict of feature_name → value
        """
        result = self.analyze(pair)

        features = {
            "mtf_overall_score": result.get("overall_score", 0),
            "mtf_confluence": result.get("confluence_score", 0),
            "mtf_bullish_ratio": (
                result.get("bullish_count", 0) /
                max(1, result.get("bullish_count", 0) + result.get("bearish_count", 0) + result.get("neutral_count", 0))
            ),
            "mtf_higher_tf_aligned": 1.0 if result.get("higher_tf_aligned", False) else 0.0,
        }

        # Per-TF trend scores
        for tf in ["15m", "1h", "4h", "1d"]:
            tf_data = result.get("tf_details", {}).get(tf, {})
            features[f"mtf_{tf}_trend"] = tf_data.get("trend", 0)
            features[f"mtf_{tf}_momentum"] = tf_data.get("momentum", 0)

        return features
