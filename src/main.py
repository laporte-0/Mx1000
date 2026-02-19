"""
Mx1000 - Main Orchestrator
Ties everything together: fetcher → indicators → AI → signals.
This is the core engine that other modules call.
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from typing import Optional, Dict
from datetime import datetime
from loguru import logger

from config.settings import get_settings
from src.data.fetcher import MarketFetcher
from src.data.models import MarketOverview, TradingSignal, PredictionResult
from src.analysis.technical import TechnicalAnalyzer
from src.analysis.signals import SignalGenerator
from src.ai.predictor import PricePredictor


class Mx1000Engine:
    """
    Main analysis engine — the heart of Mx1000.
    
    Usage:
        engine = Mx1000Engine()
        result = engine.analyze("BTC/USDT", "1h")
        print(result.signal)
    """

    def __init__(self):
        self.settings = get_settings()
        self.fetcher = MarketFetcher()
        self.analyzer = TechnicalAnalyzer()
        self.signal_gen = SignalGenerator()
        self.predictor = PricePredictor()
        logger.info("Mx1000 Engine initialized")

    def analyze(
        self,
        pair: Optional[str] = None,
        timeframe: Optional[str] = None,
        use_ai: bool = True,
    ) -> MarketOverview:
        """
        Run full analysis on a trading pair.
        
        Steps:
        1. Fetch OHLCV data from exchange
        2. Compute all technical indicators
        3. (Optional) Run AI prediction model
        4. Generate trading signal
        5. Package everything into a MarketOverview
        
        Args:
            pair: Trading pair (default from config)
            timeframe: Candle timeframe (default from config)
            use_ai: Whether to run AI prediction
            
        Returns:
            MarketOverview with ticker, indicators, signal, and prediction
        """
        pair = pair or self.settings.default_pair
        timeframe = timeframe or self.settings.default_timeframe

        logger.info(f"{'='*50}")
        logger.info(f"Analyzing {pair} ({timeframe})")
        logger.info(f"{'='*50}")

        # 1. Fetch market data
        ticker = self.fetcher.fetch_ticker(pair)
        df = self.fetcher.fetch_ohlcv(pair, timeframe, self.settings.history_limit)

        # 2. Compute technical indicators
        df, indicators = self.analyzer.compute_all(df, pair, timeframe)

        # 3. AI Prediction (optional)
        prediction = None
        if use_ai:
            try:
                prediction = self.predictor.predict(df, pair, timeframe)
            except Exception as e:
                logger.warning(f"AI prediction failed (will skip): {e}")

        # 4. Generate trading signal
        signal = self.signal_gen.generate_signal(
            df, indicators, prediction, pair, timeframe
        )

        # 5. Package result
        overview = MarketOverview(
            pair=pair,
            timeframe=timeframe,
            ticker=ticker,
            indicators=indicators,
            signal=signal,
            prediction=prediction,
        )

        self._print_summary(overview)
        return overview

    def quick_scan(self, pairs: Optional[list] = None) -> Dict[str, TradingSignal]:
        """
        Quick scan multiple pairs and return signals for each.
        
        Args:
            pairs: List of pairs (default: popular pairs from config)
            
        Returns:
            Dict mapping pair → TradingSignal
        """
        if pairs is None:
            pairs = self.settings.popular_pairs[:8]  # Top 8

        results = {}
        for pair in pairs:
            try:
                overview = self.analyze(pair, use_ai=False)  # Skip AI for speed
                results[pair] = overview.signal
            except Exception as e:
                logger.error(f"Failed to scan {pair}: {e}")

        return results

    def train_model(self, pair: Optional[str] = None, timeframe: Optional[str] = None):
        """
        Train the AI model on historical data for a pair.
        
        Args:
            pair: Trading pair
            timeframe: Candle timeframe
        """
        pair = pair or self.settings.default_pair
        timeframe = timeframe or self.settings.default_timeframe

        logger.info(f"Training model for {pair} ({timeframe})...")
        df = self.fetcher.fetch_ohlcv(pair, timeframe, self.settings.history_limit)
        df, _ = self.analyzer.compute_all(df, pair, timeframe)
        metrics = self.predictor.train(df, pair)

        logger.info("Training complete!")
        for key, value in metrics.items():
            if key != "top_features":
                logger.info(f"  {key}: {value}")
            else:
                logger.info("  Top features:")
                for feat, imp in value.items():
                    logger.info(f"    {feat}: {imp}")

        return metrics

    def _print_summary(self, overview: MarketOverview):
        """Pretty-print the analysis summary."""
        t = overview.ticker
        s = overview.signal
        ind = overview.indicators

        logger.info(f"\n{'='*50}")
        logger.info(f"  {overview.pair} ANALYSIS SUMMARY")
        logger.info(f"{'='*50}")
        logger.info(f"  Price:     ${t.price:,.2f}")
        logger.info(f"  24h:       {t.change_24h:+.2f}%")
        logger.info(f"  Volume:    ${t.volume_24h:,.0f}")
        logger.info(f"  RSI(14):   {ind.rsi_14:.1f}" if ind.rsi_14 else "  RSI(14):   N/A")
        logger.info(f"  MACD:      {ind.macd:.4f}" if ind.macd else "  MACD:      N/A")
        logger.info(f"{'='*50}")
        logger.info(f"  SIGNAL:    {s.signal.value}")
        logger.info(f"  Confidence: {s.confidence:.1%}")
        if s.entry_price:
            logger.info(f"  Entry:     ${s.entry_price:,.2f}")
        if s.stop_loss:
            logger.info(f"  Stop Loss: ${s.stop_loss:,.2f}")
        if s.take_profit:
            logger.info(f"  Take Profit: ${s.take_profit:,.2f}")
        if overview.prediction:
            p = overview.prediction
            logger.info(f"  AI Prediction: {p.predicted_direction} ({p.confidence:.1%})")
        logger.info(f"{'='*50}")
        logger.info("  Reasons:")
        for reason in s.reasons[:8]:
            logger.info(f"    • {reason}")
        logger.info(f"{'='*50}\n")
