"""
Mx1000 - Market Data Fetcher (v2)
Fetches OHLCV data, tickers, order book, and extended historical data.
Uses ccxt for unified exchange access (works with Binance, Coinbase, Kraken, etc.)
Supports paginated fetching for 1000+ candles of training data.
"""

import ccxt
import pandas as pd
import numpy as np
import time
from datetime import datetime, timedelta
from typing import Optional, List, Dict
from loguru import logger

from src.data.models import Candle, MarketData, TickerInfo

# Timeframe to milliseconds mapping
TIMEFRAME_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
    "1w": 604_800_000,
}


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

    def fetch_ohlcv_extended(
        self,
        pair: str = "BTC/USDT",
        timeframe: str = "1h",
        total_candles: int = 2000,
    ) -> pd.DataFrame:
        """
        Fetch extended historical data by paginating through the exchange API.
        Most exchanges limit to 500-1000 candles per request, so we batch.
        
        Args:
            pair: Trading pair
            timeframe: Candle timeframe
            total_candles: Total number of candles to fetch (can be 2000+)
            
        Returns:
            DataFrame with all requested candles
        """
        logger.info(f"Fetching {total_candles} {timeframe} candles for {pair} (extended)...")
        
        batch_size = 500
        tf_ms = TIMEFRAME_MS.get(timeframe, 3_600_000)
        all_data = []
        
        # Start from now and go backwards
        end_time = int(datetime.now().timestamp() * 1000)
        remaining = total_candles
        
        while remaining > 0:
            fetch_count = min(batch_size, remaining)
            since = end_time - (fetch_count * tf_ms)
            
            try:
                ohlcv = self.exchange.fetch_ohlcv(
                    pair, timeframe, since=since, limit=fetch_count
                )
                if not ohlcv:
                    break
                    
                all_data = ohlcv + all_data  # Prepend older data
                end_time = ohlcv[0][0] - 1  # Move back before the earliest fetched
                remaining -= len(ohlcv)
                
                logger.info(f"  Batch fetched: {len(ohlcv)} candles (remaining: {remaining})")
                time.sleep(self.exchange.rateLimit / 1000)  # Rate limit
                
            except Exception as e:
                logger.warning(f"Batch fetch error: {e}, continuing with what we have")
                break
        
        if not all_data:
            logger.warning("No data fetched, falling back to regular fetch")
            return self.fetch_ohlcv(pair, timeframe, min(total_candles, 500))
        
        df = pd.DataFrame(
            all_data, columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df = df.set_index("timestamp")
        df = df.astype(float)
        df = df[~df.index.duplicated(keep="first")]  # Remove duplicates
        df = df.sort_index()
        
        logger.info(
            f"Extended fetch: {len(df)} candles for {pair} | "
            f"Range: {df.index[0]} → {df.index[-1]}"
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
