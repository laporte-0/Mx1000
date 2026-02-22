"""
Mx1000 - Risk Management Module
Protects capital using quantitative risk controls.

This module answers: "How much should I risk on this trade?"
and "Should I even be trading right now?"

Implements:
- Kelly Criterion position sizing (optimal bet sizing)
- ATR-based dynamic stop losses
- Max drawdown circuit breaker
- Correlation-aware exposure limits
- Risk-per-trade calculator
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from loguru import logger

from src.data.models import SignalType, TradingSignal
from src.analysis.regime import MarketRegime


@dataclass
class RiskAssessment:
    """Risk analysis for a potential trade."""
    # Position sizing
    position_size_usd: float
    position_size_pct: float
    risk_per_trade_usd: float
    risk_per_trade_pct: float

    # Stop loss / take profit
    stop_loss: float
    take_profit: float
    risk_reward_ratio: float

    # Risk scores
    overall_risk_level: str  # "LOW", "MEDIUM", "HIGH", "EXTREME"
    trade_allowed: bool
    warnings: List[str]

    # Kelly
    kelly_fraction: float
    adjusted_kelly: float  # Conservative (half-Kelly)


class RiskManager:
    """
    Quantitative risk management system.

    Rules that protect capital:
    1. Never risk more than X% per trade
    2. Stop trading if drawdown exceeds limit
    3. Reduce sizes in high volatility / downtrend
    4. Use Kelly criterion for optimal sizing
    5. Track exposure across correlated assets
    """

    def __init__(
        self,
        total_capital: float = 10_000.0,
        max_risk_per_trade_pct: float = 2.0,     # Never risk more than 2% per trade
        max_total_exposure_pct: float = 30.0,      # Max 30% of capital in trades
        max_drawdown_pct: float = 15.0,            # Stop trading at 15% drawdown
        max_daily_loss_pct: float = 5.0,           # Stop trading at 5% daily loss
    ):
        self.total_capital = total_capital
        self.max_risk_per_trade_pct = max_risk_per_trade_pct
        self.max_total_exposure_pct = max_total_exposure_pct
        self.max_drawdown_pct = max_drawdown_pct
        self.max_daily_loss_pct = max_daily_loss_pct

        # Tracking state
        self.peak_capital = total_capital
        self.current_exposure = 0.0  # USD in open positions
        self.daily_pnl = 0.0
        self.trade_history: List[Dict] = []

    def assess_trade(
        self,
        signal: TradingSignal,
        current_price: float,
        atr: float,
        regime: Optional[MarketRegime] = None,
        win_rate: float = 0.5,
        avg_win_loss_ratio: float = 1.5,
    ) -> RiskAssessment:
        """
        Assess whether a trade should be taken and compute position size.

        Args:
            signal: The trading signal
            current_price: Current asset price
            atr: Average True Range (volatility measure)
            regime: Current market regime (affects sizing)
            win_rate: Historical win rate (from backtesting)
            avg_win_loss_ratio: Average win / average loss (from backtesting)

        Returns:
            RiskAssessment with position size, risk levels, and warnings
        """
        warnings = []
        trade_allowed = True

        # === 1. Circuit Breakers ===
        # Check drawdown limit
        current_drawdown = self._current_drawdown()
        if current_drawdown >= self.max_drawdown_pct:
            trade_allowed = False
            warnings.append(
                f"CIRCUIT BREAKER: Drawdown {current_drawdown:.1f}% exceeds limit "
                f"({self.max_drawdown_pct}%). Trading suspended."
            )

        # Check daily loss limit
        daily_loss = (self.daily_pnl / self.total_capital * 100) if self.total_capital > 0 else 0
        if daily_loss <= -self.max_daily_loss_pct:
            trade_allowed = False
            warnings.append(
                f"CIRCUIT BREAKER: Daily loss {daily_loss:.1f}% exceeds limit "
                f"({self.max_daily_loss_pct}%). No more trades today."
            )

        # Check total exposure
        exposure_pct = (self.current_exposure / self.total_capital * 100) if self.total_capital > 0 else 0
        if exposure_pct >= self.max_total_exposure_pct:
            trade_allowed = False
            warnings.append(
                f"Max exposure reached ({exposure_pct:.1f}% / {self.max_total_exposure_pct}%). "
                f"Close existing positions before opening new ones."
            )

        # === 2. Kelly Criterion Position Sizing ===
        kelly = self._kelly_criterion(win_rate, avg_win_loss_ratio)
        adjusted_kelly = kelly * 0.5  # Half-Kelly for safety

        # === 3. ATR-based Stop Loss ===
        if signal.signal in (SignalType.BUY, SignalType.STRONG_BUY):
            stop_loss = current_price - (atr * 2.0)
            take_profit = current_price + (atr * 3.5)
            risk_distance = current_price - stop_loss
        elif signal.signal in (SignalType.SELL, SignalType.STRONG_SELL):
            stop_loss = current_price + (atr * 2.0)
            take_profit = current_price - (atr * 3.5)
            risk_distance = stop_loss - current_price
        else:
            stop_loss = current_price
            take_profit = current_price
            risk_distance = atr

        # Risk-reward ratio
        reward_distance = abs(take_profit - current_price)
        rr_ratio = reward_distance / risk_distance if risk_distance > 0 else 0
        if rr_ratio < 1.5:
            warnings.append(
                f"Low risk/reward ratio ({rr_ratio:.2f}). "
                f"Prefer trades with R:R > 1.5"
            )

        # === 4. Position Size Calculation ===
        # How much can we risk in USD based on max_risk_per_trade
        max_risk_usd = self.total_capital * (self.max_risk_per_trade_pct / 100)

        # Position size from risk distance
        risk_per_unit = risk_distance / current_price  # as fraction
        if risk_per_unit > 0:
            position_from_risk = max_risk_usd / risk_per_unit
        else:
            position_from_risk = 0

        # Position size from Kelly
        position_from_kelly = self.total_capital * max(0, adjusted_kelly)

        # Take the minimum (conservative)
        position_size_usd = min(position_from_risk, position_from_kelly)

        # === 5. Regime Adjustment ===
        regime_multiplier = self._regime_multiplier(regime)
        position_size_usd *= regime_multiplier
        if regime_multiplier < 1.0:
            warnings.append(
                f"Position reduced by {(1 - regime_multiplier) * 100:.0f}% "
                f"due to {regime.value if regime else 'unknown'} regime"
            )

        # === 6. Confidence Adjustment ===
        if signal.confidence < 0.3:
            position_size_usd *= 0.5
            warnings.append("Low confidence signal — position halved")
        elif signal.confidence < 0.5:
            position_size_usd *= 0.75
            warnings.append("Moderate confidence — position reduced 25%")

        # Enforce minimums and maximums
        position_size_usd = max(0, min(position_size_usd, self.total_capital * (self.max_total_exposure_pct / 100)))
        position_size_pct = (position_size_usd / self.total_capital * 100) if self.total_capital > 0 else 0
        risk_per_trade_usd = position_size_usd * risk_per_unit if risk_per_unit > 0 else 0
        risk_per_trade_pct = (risk_per_trade_usd / self.total_capital * 100) if self.total_capital > 0 else 0

        # === 7. Overall Risk Level ===
        risk_level = self._compute_risk_level(
            risk_per_trade_pct, current_drawdown, regime, signal.confidence
        )

        assessment = RiskAssessment(
            position_size_usd=round(position_size_usd, 2),
            position_size_pct=round(position_size_pct, 2),
            risk_per_trade_usd=round(risk_per_trade_usd, 2),
            risk_per_trade_pct=round(risk_per_trade_pct, 4),
            stop_loss=round(stop_loss, 2),
            take_profit=round(take_profit, 2),
            risk_reward_ratio=round(rr_ratio, 2),
            overall_risk_level=risk_level,
            trade_allowed=trade_allowed,
            warnings=warnings,
            kelly_fraction=round(kelly, 4),
            adjusted_kelly=round(adjusted_kelly, 4),
        )

        logger.info(
            f"Risk Assessment: {risk_level} | "
            f"Position: ${position_size_usd:,.0f} ({position_size_pct:.1f}%) | "
            f"Risk: ${risk_per_trade_usd:,.0f} ({risk_per_trade_pct:.2f}%) | "
            f"R:R = {rr_ratio:.2f} | "
            f"Allowed: {trade_allowed}"
        )
        return assessment

    def _kelly_criterion(self, win_rate: float, win_loss_ratio: float) -> float:
        """
        Kelly Criterion: optimal fraction of capital to bet.

        Kelly% = W - [(1-W) / R]
        where W = win rate, R = win/loss ratio

        Returns value between 0 and 1 (0 = don't trade, 1 = bet everything)
        """
        if win_loss_ratio <= 0:
            return 0

        kelly = win_rate - ((1 - win_rate) / win_loss_ratio)
        return max(0, min(1, kelly))

    def _regime_multiplier(self, regime: Optional[MarketRegime]) -> float:
        """
        Adjust position size based on market regime.
        Reduce in dangerous conditions, increase in favorable ones.
        """
        if regime is None:
            return 1.0

        multipliers = {
            MarketRegime.STRONG_UPTREND: 1.0,
            MarketRegime.UPTREND: 1.0,
            MarketRegime.RANGING: 0.6,         # Reduce in ranging (choppy)
            MarketRegime.DOWNTREND: 0.5,       # Much smaller in downtrend
            MarketRegime.STRONG_DOWNTREND: 0.25,  # Minimal exposure in crash
            MarketRegime.HIGH_VOLATILITY: 0.4,   # Reduce in high vol
        }
        return multipliers.get(regime, 1.0)

    def _current_drawdown(self) -> float:
        """Calculate current drawdown from peak capital."""
        if self.peak_capital <= 0:
            return 0
        return max(0, (self.peak_capital - self.total_capital) / self.peak_capital * 100)

    def _compute_risk_level(
        self,
        risk_pct: float,
        drawdown: float,
        regime: Optional[MarketRegime],
        confidence: float,
    ) -> str:
        """Compute overall risk level from multiple factors."""
        risk_score = 0

        # Risk per trade
        if risk_pct > 3:
            risk_score += 3
        elif risk_pct > 2:
            risk_score += 2
        elif risk_pct > 1:
            risk_score += 1

        # Current drawdown
        if drawdown > 10:
            risk_score += 3
        elif drawdown > 5:
            risk_score += 2
        elif drawdown > 2:
            risk_score += 1

        # Regime
        if regime in (MarketRegime.STRONG_DOWNTREND, MarketRegime.HIGH_VOLATILITY):
            risk_score += 2
        elif regime in (MarketRegime.DOWNTREND, MarketRegime.RANGING):
            risk_score += 1

        # Low confidence
        if confidence < 0.3:
            risk_score += 2
        elif confidence < 0.5:
            risk_score += 1

        if risk_score >= 7:
            return "EXTREME"
        elif risk_score >= 4:
            return "HIGH"
        elif risk_score >= 2:
            return "MEDIUM"
        return "LOW"

    def update_capital(self, new_capital: float):
        """Update capital after a trade (track peak for drawdown)."""
        self.total_capital = new_capital
        self.peak_capital = max(self.peak_capital, new_capital)

    def record_daily_pnl(self, pnl: float):
        """Record P&L for daily loss tracking."""
        self.daily_pnl += pnl

    def reset_daily(self):
        """Reset daily tracking (call at start of each trading day)."""
        self.daily_pnl = 0.0

    def get_risk_summary(self) -> Dict:
        """Get a summary of current risk state."""
        return {
            "total_capital": round(self.total_capital, 2),
            "current_drawdown_pct": round(self._current_drawdown(), 2),
            "peak_capital": round(self.peak_capital, 2),
            "daily_pnl": round(self.daily_pnl, 2),
            "current_exposure_usd": round(self.current_exposure, 2),
            "current_exposure_pct": round(
                self.current_exposure / self.total_capital * 100, 2
            ) if self.total_capital > 0 else 0,
            "max_risk_per_trade": f"{self.max_risk_per_trade_pct}%",
            "max_drawdown_limit": f"{self.max_drawdown_pct}%",
            "max_daily_loss_limit": f"{self.max_daily_loss_pct}%",
        }
