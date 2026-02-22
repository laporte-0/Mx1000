"""
Mx1000 - Backtesting Engine
Tests trading signals on historical data to measure real-world performance.

This answers the critical question: "Would this strategy have made money in the past?"

Metrics computed:
- Win rate, profit factor, Sharpe ratio
- Max drawdown, longest losing streak
- Average win/loss, expectancy
- Equity curve for visualization
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from loguru import logger

from src.analysis.technical import TechnicalAnalyzer
from src.analysis.signals import SignalGenerator
from src.data.models import SignalType


@dataclass
class Trade:
    """A single backtest trade."""
    entry_time: datetime
    exit_time: Optional[datetime] = None
    direction: str = "LONG"  # LONG or SHORT
    entry_price: float = 0.0
    exit_price: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    pnl_pct: float = 0.0
    pnl_usd: float = 0.0
    exit_reason: str = ""  # "take_profit", "stop_loss", "signal_reversal", "end_of_data"
    duration_candles: int = 0


@dataclass
class BacktestResult:
    """Complete backtest performance report."""
    pair: str
    timeframe: str
    start_date: str
    end_date: str
    initial_capital: float
    final_capital: float

    # Core metrics
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0

    # Returns
    total_return_pct: float = 0.0
    annualized_return_pct: float = 0.0
    avg_win_pct: float = 0.0
    avg_loss_pct: float = 0.0
    largest_win_pct: float = 0.0
    largest_loss_pct: float = 0.0

    # Risk metrics
    max_drawdown_pct: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    profit_factor: float = 0.0
    expectancy: float = 0.0

    # Streaks
    max_winning_streak: int = 0
    max_losing_streak: int = 0

    # Trade details
    trades: List[Trade] = field(default_factory=list)
    equity_curve: List[float] = field(default_factory=list)

    @property
    def summary(self) -> Dict:
        """Get a clean summary dict."""
        return {
            "pair": self.pair,
            "timeframe": self.timeframe,
            "period": f"{self.start_date} → {self.end_date}",
            "total_trades": self.total_trades,
            "win_rate": f"{self.win_rate:.1%}",
            "total_return": f"{self.total_return_pct:+.2f}%",
            "max_drawdown": f"{self.max_drawdown_pct:.2f}%",
            "sharpe_ratio": f"{self.sharpe_ratio:.2f}",
            "profit_factor": f"{self.profit_factor:.2f}",
            "expectancy": f"{self.expectancy:+.4f}",
            "avg_win": f"{self.avg_win_pct:+.2f}%",
            "avg_loss": f"{self.avg_loss_pct:+.2f}%",
            "initial_capital": f"${self.initial_capital:,.0f}",
            "final_capital": f"${self.final_capital:,.2f}",
        }


class BacktestEngine:
    """
    Event-driven backtester that simulates trading on historical data.

    Processes candle-by-candle:
    1. Compute indicators at each step
    2. Generate signal at each step
    3. Enter trades when signal triggers
    4. Exit trades on SL/TP hit or signal reversal
    5. Track equity curve and all trade metrics
    """

    def __init__(
        self,
        initial_capital: float = 10_000.0,
        position_size_pct: float = 10.0,
        commission_pct: float = 0.1,
        slippage_pct: float = 0.05,
    ):
        """
        Args:
            initial_capital: Starting capital in USD
            position_size_pct: % of capital risked per trade
            commission_pct: Commission per trade (%)
            slippage_pct: Estimated slippage per trade (%)
        """
        self.initial_capital = initial_capital
        self.position_size_pct = position_size_pct
        self.commission_pct = commission_pct
        self.slippage_pct = slippage_pct

        self.analyzer = TechnicalAnalyzer()
        self.signal_gen = SignalGenerator()

    def run(
        self,
        df: pd.DataFrame,
        pair: str = "BTC/USDT",
        timeframe: str = "1h",
        min_confidence: float = 0.2,
    ) -> BacktestResult:
        """
        Run a backtest on historical OHLCV data.

        Args:
            df: Historical OHLCV DataFrame (should be 500+ candles)
            pair: Trading pair
            timeframe: Candle timeframe
            min_confidence: Minimum signal confidence to enter a trade

        Returns:
            BacktestResult with full metrics and trade list
        """
        logger.info(
            f"Running backtest: {pair} ({timeframe}) | "
            f"{len(df)} candles | Capital: ${self.initial_capital:,.0f}"
        )

        capital = self.initial_capital
        equity_curve = [capital]
        trades: List[Trade] = []
        current_trade: Optional[Trade] = None
        position_size_usd = 0.0

        # We need a lookback window for indicators to be computed
        lookback = 210  # enough for SMA 200 + some buffer

        for i in range(lookback, len(df)):
            # Get data up to current candle (no future data!)
            window = df.iloc[max(0, i - lookback) : i + 1].copy()

            current_candle = df.iloc[i]
            current_price = current_candle["close"]
            current_high = current_candle["high"]
            current_low = current_candle["low"]
            timestamp = df.index[i] if isinstance(df.index[i], datetime) else datetime.now()

            # Compute indicators on the window
            try:
                window, indicators = self.analyzer.compute_all(window, pair, timeframe)
            except Exception:
                equity_curve.append(capital)
                continue

            # Check open trade first
            if current_trade is not None:
                # Check stop loss
                if current_trade.direction == "LONG" and current_low <= current_trade.stop_loss:
                    exit_price = current_trade.stop_loss * (1 - self.slippage_pct / 100)
                    pnl_pct = (exit_price - current_trade.entry_price) / current_trade.entry_price
                    pnl_usd = position_size_usd * pnl_pct - (position_size_usd * self.commission_pct / 100)
                    current_trade.exit_price = exit_price
                    current_trade.exit_time = timestamp
                    current_trade.pnl_pct = pnl_pct * 100
                    current_trade.pnl_usd = pnl_usd
                    current_trade.exit_reason = "stop_loss"
                    current_trade.duration_candles = i - (len(df) - len(equity_curve))
                    trades.append(current_trade)
                    capital += pnl_usd
                    current_trade = None
                    position_size_usd = 0
                    equity_curve.append(capital)
                    continue

                # Check take profit
                elif current_trade.direction == "LONG" and current_high >= current_trade.take_profit:
                    exit_price = current_trade.take_profit * (1 - self.slippage_pct / 100)
                    pnl_pct = (exit_price - current_trade.entry_price) / current_trade.entry_price
                    pnl_usd = position_size_usd * pnl_pct - (position_size_usd * self.commission_pct / 100)
                    current_trade.exit_price = exit_price
                    current_trade.exit_time = timestamp
                    current_trade.pnl_pct = pnl_pct * 100
                    current_trade.pnl_usd = pnl_usd
                    current_trade.exit_reason = "take_profit"
                    trades.append(current_trade)
                    capital += pnl_usd
                    current_trade = None
                    position_size_usd = 0
                    equity_curve.append(capital)
                    continue

                # Check SHORT stop loss / take profit
                elif current_trade.direction == "SHORT":
                    if current_high >= current_trade.stop_loss:
                        exit_price = current_trade.stop_loss * (1 + self.slippage_pct / 100)
                        pnl_pct = (current_trade.entry_price - exit_price) / current_trade.entry_price
                        pnl_usd = position_size_usd * pnl_pct - (position_size_usd * self.commission_pct / 100)
                        current_trade.exit_price = exit_price
                        current_trade.exit_time = timestamp
                        current_trade.pnl_pct = pnl_pct * 100
                        current_trade.pnl_usd = pnl_usd
                        current_trade.exit_reason = "stop_loss"
                        trades.append(current_trade)
                        capital += pnl_usd
                        current_trade = None
                        position_size_usd = 0
                        equity_curve.append(capital)
                        continue

                    elif current_low <= current_trade.take_profit:
                        exit_price = current_trade.take_profit * (1 + self.slippage_pct / 100)
                        pnl_pct = (current_trade.entry_price - exit_price) / current_trade.entry_price
                        pnl_usd = position_size_usd * pnl_pct - (position_size_usd * self.commission_pct / 100)
                        current_trade.exit_price = exit_price
                        current_trade.exit_time = timestamp
                        current_trade.pnl_pct = pnl_pct * 100
                        current_trade.pnl_usd = pnl_usd
                        current_trade.exit_reason = "take_profit"
                        trades.append(current_trade)
                        capital += pnl_usd
                        current_trade = None
                        position_size_usd = 0
                        equity_curve.append(capital)
                        continue

            # Generate signal if not in a trade
            if current_trade is None:
                try:
                    signal = self.signal_gen.generate_signal(
                        window, indicators, None, pair, timeframe
                    )
                except Exception:
                    equity_curve.append(capital)
                    continue

                # Enter trade if signal is strong enough
                if signal.confidence >= min_confidence:
                    if signal.signal in (SignalType.BUY, SignalType.STRONG_BUY):
                        entry_price = current_price * (1 + self.slippage_pct / 100)
                        position_size_usd = capital * (self.position_size_pct / 100)
                        atr = indicators.atr_14 or (current_price * 0.02)

                        current_trade = Trade(
                            entry_time=timestamp,
                            direction="LONG",
                            entry_price=entry_price,
                            stop_loss=entry_price - (atr * 1.5),
                            take_profit=entry_price + (atr * 3.0),
                        )

                    elif signal.signal in (SignalType.SELL, SignalType.STRONG_SELL):
                        entry_price = current_price * (1 - self.slippage_pct / 100)
                        position_size_usd = capital * (self.position_size_pct / 100)
                        atr = indicators.atr_14 or (current_price * 0.02)

                        current_trade = Trade(
                            entry_time=timestamp,
                            direction="SHORT",
                            entry_price=entry_price,
                            stop_loss=entry_price + (atr * 1.5),
                            take_profit=entry_price - (atr * 3.0),
                        )

            equity_curve.append(capital)

        # Close any open trade at end of data
        if current_trade is not None:
            close_price = df["close"].iloc[-1]
            if current_trade.direction == "LONG":
                pnl_pct = (close_price - current_trade.entry_price) / current_trade.entry_price
            else:
                pnl_pct = (current_trade.entry_price - close_price) / current_trade.entry_price
            pnl_usd = position_size_usd * pnl_pct
            current_trade.exit_price = close_price
            current_trade.exit_time = df.index[-1] if isinstance(df.index[-1], datetime) else datetime.now()
            current_trade.pnl_pct = pnl_pct * 100
            current_trade.pnl_usd = pnl_usd
            current_trade.exit_reason = "end_of_data"
            trades.append(current_trade)
            capital += pnl_usd

        # Compute final metrics
        result = self._compute_metrics(
            trades, equity_curve, pair, timeframe, df
        )
        self._log_result(result)
        return result

    def _compute_metrics(
        self,
        trades: List[Trade],
        equity_curve: List[float],
        pair: str,
        timeframe: str,
        df: pd.DataFrame,
    ) -> BacktestResult:
        """Compute all backtest metrics from the trade list and equity curve."""
        result = BacktestResult(
            pair=pair,
            timeframe=timeframe,
            start_date=str(df.index[0]),
            end_date=str(df.index[-1]),
            initial_capital=self.initial_capital,
            final_capital=equity_curve[-1] if equity_curve else self.initial_capital,
            trades=trades,
            equity_curve=equity_curve,
        )

        if not trades:
            return result

        # Basic counts
        result.total_trades = len(trades)
        result.winning_trades = sum(1 for t in trades if t.pnl_pct > 0)
        result.losing_trades = sum(1 for t in trades if t.pnl_pct <= 0)
        result.win_rate = result.winning_trades / result.total_trades if result.total_trades > 0 else 0

        # Returns
        result.total_return_pct = (
            (result.final_capital - self.initial_capital) / self.initial_capital * 100
        )

        wins = [t.pnl_pct for t in trades if t.pnl_pct > 0]
        losses = [t.pnl_pct for t in trades if t.pnl_pct <= 0]

        result.avg_win_pct = np.mean(wins) if wins else 0
        result.avg_loss_pct = np.mean(losses) if losses else 0
        result.largest_win_pct = max(wins) if wins else 0
        result.largest_loss_pct = min(losses) if losses else 0

        # Profit factor
        total_gains = sum(t.pnl_usd for t in trades if t.pnl_usd > 0)
        total_losses = abs(sum(t.pnl_usd for t in trades if t.pnl_usd < 0))
        result.profit_factor = total_gains / total_losses if total_losses > 0 else float("inf")

        # Expectancy  (average $ per trade / average position size)
        avg_pnl = np.mean([t.pnl_pct for t in trades])
        result.expectancy = avg_pnl / 100

        # Max drawdown
        equity = np.array(equity_curve)
        peak = np.maximum.accumulate(equity)
        drawdown = (equity - peak) / peak * 100
        result.max_drawdown_pct = abs(np.min(drawdown))

        # Sharpe ratio (annualized)
        if len(equity_curve) > 1:
            returns = np.diff(equity_curve) / equity_curve[:-1]
            if np.std(returns) > 0:
                # Approximate annualization factor
                tf_hours = {"1m": 1/60, "5m": 5/60, "15m": 0.25, "30m": 0.5,
                            "1h": 1, "4h": 4, "1d": 24, "1w": 168}
                hours_per_candle = tf_hours.get(timeframe, 1)
                candles_per_year = 8760 / hours_per_candle
                result.sharpe_ratio = (
                    np.mean(returns) / np.std(returns) * np.sqrt(candles_per_year)
                )

                # Sortino (only penalizes downside volatility)
                downside_returns = returns[returns < 0]
                if len(downside_returns) > 0:
                    result.sortino_ratio = (
                        np.mean(returns) / np.std(downside_returns) * np.sqrt(candles_per_year)
                    )

        # Streaks
        streak_wins = 0
        streak_losses = 0
        max_win_streak = 0
        max_loss_streak = 0

        for t in trades:
            if t.pnl_pct > 0:
                streak_wins += 1
                streak_losses = 0
                max_win_streak = max(max_win_streak, streak_wins)
            else:
                streak_losses += 1
                streak_wins = 0
                max_loss_streak = max(max_loss_streak, streak_losses)

        result.max_winning_streak = max_win_streak
        result.max_losing_streak = max_loss_streak

        return result

    def _log_result(self, result: BacktestResult):
        """Log backtest results."""
        logger.info(f"\n{'='*55}")
        logger.info(f"  BACKTEST RESULTS — {result.pair} ({result.timeframe})")
        logger.info(f"{'='*55}")
        logger.info(f"  Period: {result.start_date} → {result.end_date}")
        logger.info(f"  Total Trades:     {result.total_trades}")
        logger.info(f"  Win Rate:         {result.win_rate:.1%}")
        logger.info(f"  Total Return:     {result.total_return_pct:+.2f}%")
        logger.info(f"  Max Drawdown:     {result.max_drawdown_pct:.2f}%")
        logger.info(f"  Sharpe Ratio:     {result.sharpe_ratio:.2f}")
        logger.info(f"  Profit Factor:    {result.profit_factor:.2f}")
        logger.info(f"  Avg Win:          {result.avg_win_pct:+.2f}%")
        logger.info(f"  Avg Loss:         {result.avg_loss_pct:+.2f}%")
        logger.info(f"  Expectancy:       {result.expectancy:+.4f}")
        logger.info(f"  Capital: ${result.initial_capital:,.0f} → ${result.final_capital:,.2f}")
        logger.info(f"  Longest Win Streak:  {result.max_winning_streak}")
        logger.info(f"  Longest Loss Streak: {result.max_losing_streak}")
        logger.info(f"{'='*55}\n")
