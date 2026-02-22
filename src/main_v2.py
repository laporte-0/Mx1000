"""
Mx1000 - Main Orchestrator (v2)
Wires together all modules into the complete analysis pipeline:

  Fetcher → Indicators → Regime → Sentiment → AI Ensemble → Signals v2 → Risk → Alerts

New in v2:
- Ensemble AI (XGBoost + RF + LightGBM) trained on 2000+ candles
- Market regime detection (trending/ranging/crash)
- Sentiment analysis (Fear & Greed Index)
- Multi-timeframe confluence
- Backtesting support
- Risk management with Kelly criterion
- Alert system
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from typing import Optional, Dict
from datetime import datetime
from loguru import logger

from config.settings import get_settings
from src.data.fetcher import MarketFetcher
from src.data.models import MarketOverview, TradingSignal, PredictionResult
from src.analysis.technical import TechnicalAnalyzer
from src.analysis.signals_v2 import SignalGeneratorV2
from src.analysis.regime import RegimeDetector, MarketRegime
from src.analysis.sentiment import SentimentAnalyzer
from src.analysis.multi_timeframe import MultiTimeframeAnalyzer
from src.ai.ensemble_predictor import EnsemblePredictor
from src.backtesting.engine import BacktestEngine
from src.risk.manager import RiskManager
from src.alerts.manager import AlertManager


class Mx1000Engine:
    """
    v2 analysis engine — the heart of Mx1000.

    Upgrades:
    - Uses ensemble AI (3 models voting) instead of single XGBoost
    - Fetches 2000+ candles for better training
    - Integrates regime detection + sentiment + multi-TF
    - Has backtesting built in
    - Risk management with position sizing + circuit breakers
    - Alert system for notifications

    Usage:
        engine = Mx1000Engine()
        result = engine.analyze("BTC/USDT", "1h")
        backtest = engine.backtest("BTC/USDT", "1h")
        engine.train_model("BTC/USDT")
    """

    def __init__(self):
        self.settings = get_settings()
        self.fetcher = MarketFetcher()
        self.analyzer = TechnicalAnalyzer()
        self.signal_gen = SignalGeneratorV2()
        self.predictor = EnsemblePredictor()
        self.regime_detector = RegimeDetector()
        self.sentiment_analyzer = SentimentAnalyzer()
        self.mtf_analyzer = MultiTimeframeAnalyzer(self.fetcher)
        self.backtester = BacktestEngine()
        self.risk_manager = RiskManager()
        self.alert_manager = AlertManager()
        logger.info("Mx1000 v2 Engine initialized (all modules loaded)")

    def analyze(
        self,
        pair: Optional[str] = None,
        timeframe: Optional[str] = None,
        use_ai: bool = True,
        use_sentiment: bool = True,
        use_mtf: bool = False,  # Off by default (slower — fetches multiple TFs)
    ) -> MarketOverview:
        """
        Run full v2 analysis on a trading pair.

        Pipeline:
        1. Fetch OHLCV data from exchange
        2. Compute all technical indicators
        3. Detect market regime
        4. Fetch sentiment data (Fear & Greed)
        5. (Optional) Multi-timeframe confluence analysis
        6. (Optional) AI ensemble prediction
        7. Generate v2 trading signal (all inputs combined)
        8. Risk assessment
        9. Package into MarketOverview
        """
        pair = pair or self.settings.default_pair
        timeframe = timeframe or self.settings.default_timeframe

        logger.info(f"\n{'='*55}")
        logger.info(f"  Mx1000 v2 — Analyzing {pair} ({timeframe})")
        logger.info(f"{'='*55}")

        # 1. Fetch market data
        ticker = self.fetcher.fetch_ticker(pair)
        df = self.fetcher.fetch_ohlcv(pair, timeframe, self.settings.history_limit)

        # 2. Compute technical indicators
        df, indicators = self.analyzer.compute_all(df, pair, timeframe)

        # 3. Detect market regime
        regime, regime_details = self.regime_detector.detect(df)
        regime_advice = self.regime_detector.get_regime_advice(regime)

        # 4. Fetch sentiment data
        sentiment = None
        if use_sentiment:
            try:
                sentiment = self.sentiment_analyzer.analyze()
            except Exception as e:
                logger.warning(f"Sentiment analysis failed: {e}")

        # 5. Multi-timeframe analysis (optional — slower)
        mtf_result = None
        if use_mtf:
            try:
                mtf_result = self.mtf_analyzer.analyze(pair)
            except Exception as e:
                logger.warning(f"MTF analysis failed: {e}")

        # 6. AI Prediction
        prediction = None
        if use_ai:
            try:
                prediction = self.predictor.predict(df, pair, timeframe)
            except Exception as e:
                logger.warning(f"AI prediction failed: {e}")

        # 7. Generate v2 signal
        signal = self.signal_gen.generate_signal(
            df, indicators, prediction, regime, regime_details,
            sentiment, mtf_result, pair, timeframe
        )

        # 8. Risk assessment
        risk_assessment = None
        try:
            risk_assessment = self.risk_manager.assess_trade(
                signal,
                ticker.price,
                indicators.atr_14 or (ticker.price * 0.02),
                regime,
            )
        except Exception as e:
            logger.warning(f"Risk assessment failed: {e}")

        # 9. Check alerts
        self.alert_manager.check_signal_alerts(signal)

        # 10. Package result
        overview = MarketOverview(
            pair=pair,
            timeframe=timeframe,
            ticker=ticker,
            indicators=indicators,
            signal=signal,
            prediction=prediction,
        )

        self._print_summary(overview, regime, regime_advice, sentiment, risk_assessment)
        return overview

    def quick_scan(self, pairs: Optional[list] = None) -> Dict[str, TradingSignal]:
        """Quick scan multiple pairs (no AI, no MTF for speed)."""
        if pairs is None:
            pairs = self.settings.popular_pairs[:8]

        results = {}
        for pair in pairs:
            try:
                overview = self.analyze(pair, use_ai=False, use_sentiment=False, use_mtf=False)
                results[pair] = overview.signal
            except Exception as e:
                logger.error(f"Failed to scan {pair}: {e}")

        return results

    def train_model(
        self,
        pair: Optional[str] = None,
        timeframe: Optional[str] = None,
        extended: bool = True,
    ) -> Dict:
        """
        Train the ensemble AI model.

        Args:
            pair: Trading pair
            timeframe: Candle timeframe
            extended: Use extended fetch (2000+ candles) for better training
        """
        pair = pair or self.settings.default_pair
        timeframe = timeframe or self.settings.default_timeframe

        logger.info(f"Training ensemble model for {pair} ({timeframe})...")

        # Fetch data — extended for better training
        if extended:
            df = self.fetcher.fetch_ohlcv_extended(pair, timeframe, total_candles=2000)
        else:
            df = self.fetcher.fetch_ohlcv(pair, timeframe, self.settings.history_limit)

        # Compute indicators
        df, _ = self.analyzer.compute_all(df, pair, timeframe)

        # Train ensemble
        metrics = self.predictor.train(df, pair)

        logger.info("Training complete!")
        logger.info(f"  Ensemble Accuracy: {metrics['ensemble_accuracy']:.2%}")
        logger.info(f"  F1 Score: {metrics['ensemble_f1']:.4f}")
        logger.info(f"  Samples: {metrics['total_samples']}, Features: {metrics['num_features']}")
        for name, acc in metrics.get("per_model_accuracy", {}).items():
            logger.info(f"  {name}: {acc:.2%}")

        return metrics

    def backtest(
        self,
        pair: Optional[str] = None,
        timeframe: Optional[str] = None,
        candles: int = 2000,
    ) -> Dict:
        """
        Run a backtest on historical data.

        Returns the backtest result summary.
        """
        pair = pair or self.settings.default_pair
        timeframe = timeframe or self.settings.default_timeframe

        logger.info(f"Backtesting {pair} ({timeframe}) with {candles} candles...")

        # Fetch extended historical data
        df = self.fetcher.fetch_ohlcv_extended(pair, timeframe, total_candles=candles)

        # Run backtest
        result = self.backtester.run(df, pair, timeframe)

        return result.summary

    def _print_summary(self, overview, regime, regime_advice, sentiment, risk_assessment):
        """Pretty-print the v2 analysis summary."""
        t = overview.ticker
        s = overview.signal
        ind = overview.indicators

        logger.info(f"\n{'='*55}")
        logger.info(f"  {overview.pair} ANALYSIS SUMMARY (v2)")
        logger.info(f"{'='*55}")
        logger.info(f"  Price:       ${t.price:,.2f}")
        logger.info(f"  24h Change:  {t.change_24h:+.2f}%")
        logger.info(f"  Volume:      ${t.volume_24h:,.0f}")
        if ind.rsi_14:
            logger.info(f"  RSI(14):     {ind.rsi_14:.1f}")
        if ind.macd:
            logger.info(f"  MACD:        {ind.macd:.4f}")
        logger.info(f"  Regime:      {regime.value}")
        if sentiment:
            logger.info(f"  Sentiment:   {sentiment.fear_greed_label} ({sentiment.fear_greed_value}/100)")
        logger.info(f"{'='*55}")
        logger.info(f"  SIGNAL:      {s.signal.value}")
        logger.info(f"  Confidence:  {s.confidence:.1%}")
        if s.entry_price:
            logger.info(f"  Entry:       ${s.entry_price:,.2f}")
        if s.stop_loss:
            logger.info(f"  Stop Loss:   ${s.stop_loss:,.2f}")
        if s.take_profit:
            logger.info(f"  Take Profit: ${s.take_profit:,.2f}")
        if overview.prediction:
            p = overview.prediction
            logger.info(f"  AI Predict:  {p.predicted_direction} ({p.confidence:.1%})")
        if risk_assessment:
            logger.info(f"  Risk Level:  {risk_assessment.overall_risk_level}")
            logger.info(f"  Position $:  ${risk_assessment.position_size_usd:,.0f}")
            logger.info(f"  R:R Ratio:   {risk_assessment.risk_reward_ratio:.2f}")
        logger.info(f"{'='*55}")
        logger.info(f"  Regime Advice: {regime_advice}")
        if sentiment:
            logger.info(f"  Sentiment Advice: {sentiment.advice}")
        logger.info(f"{'='*55}")
        logger.info("  Signal Reasons:")
        for reason in s.reasons[:10]:
            logger.info(f"    • {reason}")
        if risk_assessment and risk_assessment.warnings:
            logger.info("  Risk Warnings:")
            for w in risk_assessment.warnings:
                logger.info(f"    ⚠ {w}")
        logger.info(f"{'='*55}\n")
