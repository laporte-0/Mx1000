"""
Mx1000 - Market Data Fetcher
Fetches OHLCV data, tickers, and order book from crypto exchanges.
Uses ccxt for unified exchange access (works with Binance, Coinbase, Kraken, etc.)
"""

import ccxt
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, List, Dict
from loguru import logger

from src.data.models import Candle, MarketData, TickerInfo


class MarketFetcher:
    """
    Fetches cryptocurrency market data from exchanges.
    
    By default uses Binance (no API key needed for public data).
    You can switch to any exchange supported by ccxt.
    """

    def __init__(
        self,
        exchange_id: str = "binance",
        api_key: Optional[str] = None,
        secret: Optional[str] = None,
    ):
        """
        Initialize the market data fetcher.
        
        Args:
            exchange_id: Exchange name (binance, coinbase, kraken, etc.)
            api_key: Optional API key for authenticated endpoints
            secret: Optional secret key
        """
        exchange_class = getattr(ccxt, exchange_id, None)
        if exchange_class is None:
            raise ValueError(f"Exchange '{exchange_id}' not supported. See ccxt docs.")

        config = {"enableRateLimit": True}
        if api_key:
            config["apiKey"] = api_key
        if secret:
            config["secret"] = secret

        self.exchange = exchange_class(config)
        self.exchange_id = exchange_id
        logger.info(f"Initialized fetcher for {exchange_id}")

    def fetch_ohlcv(
        self,
        pair: str = "BTC/USDT",
        timeframe: str = "1h",
        limit: int = 500,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV (candlestick) data as a pandas DataFrame.
        
        Args:
            pair: Trading pair (e.g., "BTC/USDT")
            timeframe: Candle timeframe (1m, 5m, 15m, 1h, 4h, 1d)
            limit: Number of candles to fetch
            
        Returns:
            DataFrame with columns: timestamp, open, high, low, close, volume
        """
        logger.info(f"Fetching {limit} {timeframe} candles for {pair}")

        try:
            ohlcv = self.exchange.fetch_ohlcv(pair, timeframe, limit=limit)
        except ccxt.NetworkError as e:
            logger.error(f"Network error fetching {pair}: {e}")
            raise
        except ccxt.ExchangeError as e:
            logger.error(f"Exchange error fetching {pair}: {e}")
            raise

        df = pd.DataFrame(
            ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df = df.set_index("timestamp")
        df = df.astype(float)

        logger.info(
            f"Fetched {len(df)} candles for {pair} | "
            f"Range: {df.index[0]} → {df.index[-1]} | "
            f"Last close: ${df['close'].iloc[-1]:,.2f}"
        )
        return df

    def fetch_ticker(self, pair: str = "BTC/USDT") -> TickerInfo:
        """
        Fetch current ticker (price, 24h change, volume, etc.).
        
        Args:
            pair: Trading pair
            
        Returns:
            TickerInfo with current market snapshot
        """
        logger.info(f"Fetching ticker for {pair}")

        try:
            ticker = self.exchange.fetch_ticker(pair)
        except Exception as e:
            logger.error(f"Error fetching ticker for {pair}: {e}")
            raise

        return TickerInfo(
            pair=pair,
            price=ticker.get("last", 0),
            change_24h=ticker.get("percentage", 0) or 0,
            high_24h=ticker.get("high", 0) or 0,
            low_24h=ticker.get("low", 0) or 0,
            volume_24h=ticker.get("quoteVolume", 0) or 0,
        )

    def fetch_multiple_tickers(self, pairs: List[str]) -> Dict[str, TickerInfo]:
        """
        Fetch tickers for multiple pairs at once.
        
        Args:
            pairs: List of trading pairs
            
        Returns:
            Dict mapping pair → TickerInfo
        """
        results = {}
        try:
            tickers = self.exchange.fetch_tickers(pairs)
            for pair in pairs:
                if pair in tickers:
                    t = tickers[pair]
                    results[pair] = TickerInfo(
                        pair=pair,
                        price=t.get("last", 0),
                        change_24h=t.get("percentage", 0) or 0,
                        high_24h=t.get("high", 0) or 0,
                        low_24h=t.get("low", 0) or 0,
                        volume_24h=t.get("quoteVolume", 0) or 0,
                    )
        except Exception as e:
            logger.error(f"Error fetching multiple tickers: {e}")
            # Fallback: fetch individually
            for pair in pairs:
                try:
                    results[pair] = self.fetch_ticker(pair)
                except Exception:
                    logger.warning(f"Skipping {pair} — fetch failed")

        return results

    def fetch_order_book(self, pair: str = "BTC/USDT", limit: int = 20) -> dict:
        """
        Fetch the order book (bids and asks).
        
        Args:
            pair: Trading pair
            limit: Number of levels
            
        Returns:
            Dict with 'bids', 'asks', and computed 'spread'
        """
        try:
            book = self.exchange.fetch_order_book(pair, limit)
            best_bid = book["bids"][0][0] if book["bids"] else 0
            best_ask = book["asks"][0][0] if book["asks"] else 0
            spread = ((best_ask - best_bid) / best_bid * 100) if best_bid else 0

            return {
                "pair": pair,
                "bids": book["bids"][:limit],
                "asks": book["asks"][:limit],
                "best_bid": best_bid,
                "best_ask": best_ask,
                "spread_pct": round(spread, 4),
            }
        except Exception as e:
            logger.error(f"Error fetching order book for {pair}: {e}")
            raise

    def get_available_pairs(self, quote_currency: str = "USDT") -> List[str]:
        """
        Get all available trading pairs for a quote currency.
        
        Args:
            quote_currency: Filter by quote (e.g., "USDT", "BTC")
            
        Returns:
            List of trading pairs
        """
        try:
            self.exchange.load_markets()
            pairs = [
                symbol
                for symbol in self.exchange.symbols
                if symbol.endswith(f"/{quote_currency}")
            ]
            return sorted(pairs)
        except Exception as e:
            logger.error(f"Error loading markets: {e}")
            return []

    def fetch_multi_timeframe(
        self,
        pair: str = "BTC/USDT",
        timeframes: List[str] = None,
        limit: int = 200,
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch data for multiple timeframes (useful for multi-timeframe analysis).
        
        Args:
            pair: Trading pair
            timeframes: List of timeframes (default: ["15m", "1h", "4h", "1d"])
            limit: Candles per timeframe
            
        Returns:
            Dict mapping timeframe → DataFrame
        """
        if timeframes is None:
            timeframes = ["15m", "1h", "4h", "1d"]

        results = {}
        for tf in timeframes:
            try:
                results[tf] = self.fetch_ohlcv(pair, tf, limit)
            except Exception as e:
                logger.warning(f"Failed to fetch {tf} data for {pair}: {e}")

        return results
