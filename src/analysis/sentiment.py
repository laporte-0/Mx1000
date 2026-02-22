"""
Mx1000 - Sentiment Analyzer
Fetches market sentiment data from public APIs:
- Fear & Greed Index (alternative.me)
- Bitcoin dominance
- Open interest / funding rates
- Social momentum signals

Sentiment is a leading indicator — when everyone is greedy, it's time to be careful.
When everyone is fearful, opportunities arise.
"""

import requests
import pandas as pd
from typing import Dict, Optional, Tuple
from datetime import datetime
from loguru import logger
from pydantic import BaseModel, Field


class SentimentData(BaseModel):
    """Aggregated sentiment snapshot."""
    fear_greed_value: int = Field(ge=0, le=100)
    fear_greed_label: str  # "Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"
    fear_greed_yesterday: Optional[int] = None
    fear_greed_last_week: Optional[int] = None
    btc_dominance: Optional[float] = None
    total_market_cap: Optional[float] = None
    market_cap_change_24h: Optional[float] = None
    sentiment_score: float = Field(ge=-1.0, le=1.0)  # Normalized: -1 (extreme fear) to +1 (extreme greed)
    advice: str = ""
    fetched_at: datetime = Field(default_factory=datetime.now)


class SentimentAnalyzer:
    """
    Fetches and analyzes market sentiment from multiple free APIs.
    No API keys required.
    """

    FEAR_GREED_URL = "https://api.alternative.me/fng/"
    GLOBAL_DATA_URL = "https://api.coingecko.com/api/v3/global"

    def analyze(self) -> SentimentData:
        """
        Fetch all sentiment data and produce a normalized sentiment score.
        
        Returns:
            SentimentData with fear/greed, dominance, and overall score
        """
        # Fetch Fear & Greed Index
        fg_value, fg_label, fg_yesterday, fg_week = self._fetch_fear_greed()
        
        # Fetch global market data
        btc_dom, total_mcap, mcap_change = self._fetch_global_data()

        # Compute normalized sentiment score (-1 to +1)
        # Fear & Greed: 0-100 → map to -1 to +1
        fg_score = (fg_value - 50) / 50  # 0→-1, 50→0, 100→+1

        # Trend component: is fear/greed getting worse or better?
        trend_score = 0
        if fg_yesterday is not None:
            change = fg_value - fg_yesterday
            trend_score = max(-0.3, min(0.3, change / 30))

        # Market cap momentum
        mcap_score = 0
        if mcap_change is not None:
            mcap_score = max(-0.2, min(0.2, mcap_change / 10))

        # Weighted sentiment
        sentiment_score = (fg_score * 0.6) + (trend_score * 0.2) + (mcap_score * 0.2)
        sentiment_score = max(-1.0, min(1.0, sentiment_score))

        # Generate advice
        advice = self._generate_advice(fg_value, fg_label, sentiment_score)

        result = SentimentData(
            fear_greed_value=fg_value,
            fear_greed_label=fg_label,
            fear_greed_yesterday=fg_yesterday,
            fear_greed_last_week=fg_week,
            btc_dominance=btc_dom,
            total_market_cap=total_mcap,
            market_cap_change_24h=mcap_change,
            sentiment_score=round(sentiment_score, 4),
            advice=advice,
        )

        logger.info(
            f"Sentiment: {fg_label} ({fg_value}/100) | "
            f"Score: {sentiment_score:+.3f} | "
            f"BTC dom: {btc_dom:.1f}%" if btc_dom else
            f"Sentiment: {fg_label} ({fg_value}/100) | Score: {sentiment_score:+.3f}"
        )
        return result

    def _fetch_fear_greed(self) -> Tuple[int, str, Optional[int], Optional[int]]:
        """Fetch the Fear & Greed Index from alternative.me."""
        try:
            resp = requests.get(
                self.FEAR_GREED_URL,
                params={"limit": 7, "format": "json"},
                timeout=10,
            )
            resp.raise_for_status()
            data = resp.json()["data"]

            today = data[0]
            value = int(today["value"])
            label = today["value_classification"]

            yesterday = int(data[1]["value"]) if len(data) > 1 else None
            last_week = int(data[6]["value"]) if len(data) > 6 else None

            return value, label, yesterday, last_week

        except Exception as e:
            logger.warning(f"Fear & Greed fetch failed: {e}")
            return 50, "Neutral", None, None  # Default neutral

    def _fetch_global_data(self) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        """Fetch global crypto market data from CoinGecko."""
        try:
            resp = requests.get(self.GLOBAL_DATA_URL, timeout=10)
            resp.raise_for_status()
            data = resp.json()["data"]

            btc_dom = data.get("market_cap_percentage", {}).get("btc")
            total_mcap = data.get("total_market_cap", {}).get("usd")
            mcap_change = data.get("market_cap_change_percentage_24h_usd")

            return (
                round(btc_dom, 2) if btc_dom else None,
                round(total_mcap, 0) if total_mcap else None,
                round(mcap_change, 2) if mcap_change else None,
            )

        except Exception as e:
            logger.warning(f"Global data fetch failed: {e}")
            return None, None, None

    def _generate_advice(self, value: int, label: str, score: float) -> str:
        """Generate sentiment-aware trading advice."""
        if value <= 20:
            return (
                "Extreme Fear — historically the best time to accumulate. "
                "Markets are oversold and panic is high. Consider DCA buying if fundamentals are intact."
            )
        elif value <= 35:
            return (
                "Fear in the market — potential opportunity forming. "
                "Smart money often buys when others are afraid. Watch for reversal confirmations."
            )
        elif value <= 55:
            return (
                "Neutral sentiment — no extreme signals. "
                "Follow technical analysis for direction. Trade normally with proper risk management."
            )
        elif value <= 75:
            return (
                "Greed rising — the market is getting confident. "
                "Be cautious adding new positions. Tighten stop-losses on existing trades."
            )
        else:
            return (
                "Extreme Greed — danger zone. Historically leads to corrections. "
                "Consider taking profits. Do NOT FOMO into new positions. Protect your capital."
            )

    def get_sentiment_features(self) -> Dict[str, float]:
        """
        Get sentiment as features for the ML model.
        
        Returns:
            Dict of feature_name → value
        """
        data = self.analyze()
        return {
            "sentiment_fear_greed": data.fear_greed_value / 100,  # 0-1
            "sentiment_score": data.sentiment_score,
            "sentiment_fg_trend": (
                (data.fear_greed_value - data.fear_greed_yesterday) / 100
                if data.fear_greed_yesterday else 0
            ),
            "sentiment_fg_weekly_trend": (
                (data.fear_greed_value - data.fear_greed_last_week) / 100
                if data.fear_greed_last_week else 0
            ),
            "btc_dominance": data.btc_dominance / 100 if data.btc_dominance else 0.5,
            "market_cap_change_24h": (data.market_cap_change_24h or 0) / 100,
        }
