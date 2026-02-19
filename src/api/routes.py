"""
Mx1000 - FastAPI Backend
REST API for the trading analysis engine.
Run with: uvicorn src.api.routes:app --reload
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional, List
from loguru import logger

from config.settings import get_settings
from src.main import Mx1000Engine
from src.portfolio.manager import PortfolioManager
from src.data.models import SignalType

# Initialize
app = FastAPI(
    title="Mx1000 - AI Crypto Analyzer",
    description="AI-powered cryptocurrency market analysis and trading signals",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy-loaded engine
_engine = None
_portfolio = None


def get_engine() -> Mx1000Engine:
    global _engine
    if _engine is None:
        _engine = Mx1000Engine()
    return _engine


def get_portfolio() -> PortfolioManager:
    global _portfolio
    if _portfolio is None:
        _portfolio = PortfolioManager(get_engine().fetcher)
    return _portfolio


# =============================================
#  ENDPOINTS
# =============================================


@app.get("/")
async def root():
    """Health check."""
    return {
        "name": "Mx1000 - AI Crypto Analyzer",
        "status": "running",
        "version": "1.0.0",
    }


@app.get("/analyze/{pair}")
async def analyze_pair(
    pair: str,
    timeframe: str = Query(default="1h", description="Candle timeframe"),
    use_ai: bool = Query(default=True, description="Use AI prediction"),
):
    """
    Run full analysis on a trading pair.
    
    Example: /analyze/BTC_USDT?timeframe=4h&use_ai=true
    (Use underscore instead of slash in pair)
    """
    pair = pair.replace("_", "/").upper()
    try:
        engine = get_engine()
        overview = engine.analyze(pair, timeframe, use_ai)
        return {
            "pair": overview.pair,
            "timeframe": overview.timeframe,
            "ticker": {
                "price": overview.ticker.price,
                "change_24h": overview.ticker.change_24h,
                "high_24h": overview.ticker.high_24h,
                "low_24h": overview.ticker.low_24h,
                "volume_24h": overview.ticker.volume_24h,
            },
            "indicators": {
                "rsi_14": overview.indicators.rsi_14,
                "macd": overview.indicators.macd,
                "macd_signal": overview.indicators.macd_signal,
                "bb_upper": overview.indicators.bb_upper,
                "bb_middle": overview.indicators.bb_middle,
                "bb_lower": overview.indicators.bb_lower,
                "sma_20": overview.indicators.sma_20,
                "sma_50": overview.indicators.sma_50,
                "sma_200": overview.indicators.sma_200,
                "atr_14": overview.indicators.atr_14,
                "stoch_k": overview.indicators.stoch_k,
                "stoch_d": overview.indicators.stoch_d,
            },
            "signal": {
                "type": overview.signal.signal.value,
                "confidence": overview.signal.confidence,
                "entry_price": overview.signal.entry_price,
                "stop_loss": overview.signal.stop_loss,
                "take_profit": overview.signal.take_profit,
                "reasons": overview.signal.reasons,
            },
            "prediction": {
                "direction": overview.prediction.predicted_direction,
                "confidence": overview.prediction.confidence,
                "change_pct": overview.prediction.predicted_change_pct,
            } if overview.prediction else None,
        }
    except Exception as e:
        logger.error(f"Analysis failed for {pair}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/scan")
async def scan_market(
    pairs: Optional[str] = Query(
        default=None,
        description="Comma-separated pairs (e.g., BTC_USDT,ETH_USDT)",
    ),
):
    """Scan multiple pairs and return signals."""
    engine = get_engine()
    if pairs:
        pair_list = [p.replace("_", "/").upper() for p in pairs.split(",")]
    else:
        pair_list = None

    try:
        signals = engine.quick_scan(pair_list)
        return {
            pair: {
                "signal": sig.signal.value,
                "confidence": sig.confidence,
                "entry": sig.entry_price,
                "stop_loss": sig.stop_loss,
                "take_profit": sig.take_profit,
                "reasons": sig.reasons[:3],
            }
            for pair, sig in signals.items()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/train/{pair}")
async def train_model(
    pair: str,
    timeframe: str = Query(default="1h"),
):
    """Train the AI model for a specific pair."""
    pair = pair.replace("_", "/").upper()
    try:
        engine = get_engine()
        metrics = engine.train_model(pair, timeframe)
        return {"pair": pair, "timeframe": timeframe, "metrics": metrics}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/portfolio")
async def get_portfolio_summary():
    """Get portfolio summary with P&L."""
    try:
        pm = get_portfolio()
        summary = pm.get_summary()
        return {
            "total_value_usd": summary.total_value_usd,
            "total_pnl_pct": summary.total_pnl_pct,
            "holdings": pm.list_holdings(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/portfolio/add")
async def add_to_portfolio(
    asset: str = Query(..., description="Asset symbol (BTC, ETH, etc.)"),
    amount: float = Query(..., description="Amount held"),
    avg_price: float = Query(..., description="Average buy price in USD"),
):
    """Add a holding to your portfolio."""
    pm = get_portfolio()
    pm.add_holding(asset, amount, avg_price)
    return {"status": "ok", "message": f"Added {amount} {asset} @ ${avg_price}"}


@app.delete("/portfolio/remove")
async def remove_from_portfolio(
    asset: str = Query(...),
    amount: Optional[float] = Query(default=None),
):
    """Remove a holding from your portfolio."""
    pm = get_portfolio()
    pm.remove_holding(asset, amount)
    return {"status": "ok", "message": f"Removed {asset}"}


@app.get("/pairs")
async def get_available_pairs(
    quote: str = Query(default="USDT", description="Quote currency"),
):
    """Get all available trading pairs."""
    engine = get_engine()
    pairs = engine.fetcher.get_available_pairs(quote)
    return {"quote": quote, "count": len(pairs), "pairs": pairs[:100]}
