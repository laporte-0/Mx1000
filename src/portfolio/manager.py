"""
Mx1000 - Portfolio Manager
Tracks your holdings, computes P&L, and generates recommendations.
"""

import json
import os
from typing import List, Dict, Optional
from datetime import datetime
from loguru import logger

from src.data.models import PortfolioHolding, PortfolioSummary, TradingSignal
from src.data.fetcher import MarketFetcher


PORTFOLIO_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    "data",
    "portfolio.json",
)


class PortfolioManager:
    """
    Manages your crypto portfolio holdings.
    
    Features:
    - Track holdings (asset, amount, avg buy price)
    - Auto-fetch current prices
    - Compute P&L per holding and total
    - Combine with signals for portfolio-aware recommendations
    """

    def __init__(self, fetcher: Optional[MarketFetcher] = None):
        self.fetcher = fetcher or MarketFetcher()
        self.holdings: List[PortfolioHolding] = []
        self._load_portfolio()

    def _load_portfolio(self):
        """Load portfolio from disk."""
        if os.path.exists(PORTFOLIO_FILE):
            try:
                with open(PORTFOLIO_FILE, "r") as f:
                    data = json.load(f)
                self.holdings = [PortfolioHolding(**h) for h in data]
                logger.info(f"Portfolio loaded: {len(self.holdings)} holdings")
            except Exception as e:
                logger.warning(f"Could not load portfolio: {e}")
                self.holdings = []
        else:
            self.holdings = []

    def _save_portfolio(self):
        """Save portfolio to disk."""
        os.makedirs(os.path.dirname(PORTFOLIO_FILE), exist_ok=True)
        data = [h.model_dump() for h in self.holdings]
        with open(PORTFOLIO_FILE, "w") as f:
            json.dump(data, f, indent=2)
        logger.info("Portfolio saved")

    def add_holding(self, asset: str, amount: float, avg_buy_price: float):
        """
        Add or update a holding.
        
        Args:
            asset: Asset symbol (e.g., "BTC", "ETH")
            amount: Amount held
            avg_buy_price: Average purchase price in USD
        """
        # Check if already exists
        for h in self.holdings:
            if h.asset.upper() == asset.upper():
                # Update existing: recalculate weighted average
                total_cost = (h.amount * h.avg_buy_price) + (amount * avg_buy_price)
                h.amount += amount
                h.avg_buy_price = total_cost / h.amount if h.amount > 0 else 0
                logger.info(f"Updated {asset}: {h.amount} @ ${h.avg_buy_price:.2f}")
                self._save_portfolio()
                return

        # New holding
        holding = PortfolioHolding(
            asset=asset.upper(),
            amount=amount,
            avg_buy_price=avg_buy_price,
        )
        self.holdings.append(holding)
        logger.info(f"Added {asset}: {amount} @ ${avg_buy_price:.2f}")
        self._save_portfolio()

    def remove_holding(self, asset: str, amount: Optional[float] = None):
        """
        Remove an asset or reduce its amount.
        
        Args:
            asset: Asset symbol
            amount: Amount to remove (None = remove entirely)
        """
        for i, h in enumerate(self.holdings):
            if h.asset.upper() == asset.upper():
                if amount is None or amount >= h.amount:
                    self.holdings.pop(i)
                    logger.info(f"Removed {asset} from portfolio")
                else:
                    h.amount -= amount
                    logger.info(f"Reduced {asset} to {h.amount}")
                self._save_portfolio()
                return
        logger.warning(f"{asset} not found in portfolio")

    def get_summary(
        self, signals: Optional[Dict[str, TradingSignal]] = None
    ) -> PortfolioSummary:
        """
        Get full portfolio summary with current prices and P&L.
        
        Args:
            signals: Optional dict of pair → TradingSignal for recommendations
            
        Returns:
            PortfolioSummary with all holdings valued at current prices
        """
        if not self.holdings:
            return PortfolioSummary(
                holdings=[],
                total_value_usd=0,
                total_pnl_pct=0,
            )

        # Fetch current prices
        pairs = [f"{h.asset}/USDT" for h in self.holdings if h.asset != "USDT"]
        tickers = self.fetcher.fetch_multiple_tickers(pairs) if pairs else {}

        total_value = 0
        total_cost = 0
        updated_holdings = []

        for h in self.holdings:
            if h.asset == "USDT":
                h.current_price = 1.0
            else:
                pair = f"{h.asset}/USDT"
                if pair in tickers:
                    h.current_price = tickers[pair].price

            current_val = h.current_value or 0
            total_value += current_val
            total_cost += h.amount * h.avg_buy_price
            updated_holdings.append(h)

        total_pnl_pct = (
            ((total_value - total_cost) / total_cost * 100) if total_cost > 0 else 0
        )

        # Filter applicable signals as recommendations
        recommendations = []
        if signals:
            for h in self.holdings:
                pair = f"{h.asset}/USDT"
                if pair in signals:
                    recommendations.append(signals[pair])

        summary = PortfolioSummary(
            holdings=updated_holdings,
            total_value_usd=round(total_value, 2),
            total_pnl_pct=round(total_pnl_pct, 2),
            recommendations=recommendations,
        )

        logger.info(
            f"Portfolio: ${total_value:,.2f} | P&L: {total_pnl_pct:+.2f}% | "
            f"{len(self.holdings)} holdings"
        )
        return summary

    def list_holdings(self) -> List[Dict]:
        """Get a simple list of holdings for display."""
        return [
            {
                "asset": h.asset,
                "amount": h.amount,
                "avg_buy_price": h.avg_buy_price,
                "current_price": h.current_price,
                "value": h.current_value,
                "pnl_pct": h.pnl_pct,
            }
            for h in self.holdings
        ]
