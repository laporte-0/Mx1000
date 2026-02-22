"""
Mx1000 - Advanced Feature Engineering (v2)
Builds a much richer feature set for ML training:
- All original price/volume/indicator features
- Regime features (market state encoding)
- Sentiment features (fear & greed, dominance)
- Multi-timeframe features (confluence scoring)
- Advanced statistical features (Hurst exponent, fractal dimension)
- Pattern recognition features
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict, Optional
from loguru import logger


class FeatureEngineerV2:
    """
    Advanced feature engineering for the ensemble AI model.

    Produces 80-120 features organized in categories:
    1. Price action & returns
    2. Candle patterns
    3. Indicator-derived (RSI position, MACD divergence, BB squeeze)
    4. Volume dynamics
    5. Statistical (z-scores, skew, kurtosis, Hurst)
    6. Lag features
    7. External features (sentiment, regime) — injected separately
    """

    PREDICTION_HORIZON = 5

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Build the full feature matrix from OHLCV + indicator data.

        Args:
            df: DataFrame with OHLCV and computed indicators

        Returns:
            DataFrame with all features + target column
        """
        logger.info("Building v2 ML features...")
        feat = df.copy()

        # === 1. Price Action & Returns ===
        for period in [1, 2, 3, 5, 10, 20]:
            feat[f"returns_{period}"] = feat["close"].pct_change(period)

        feat["log_return"] = np.log(feat["close"] / feat["close"].shift(1))
        feat["high_low_range"] = (feat["high"] - feat["low"]) / feat["close"]
        feat["close_open_range"] = (feat["close"] - feat["open"]) / feat["open"]

        # Rolling volatility at different windows
        for window in [5, 10, 20, 50]:
            feat[f"volatility_{window}"] = feat["close"].pct_change().rolling(window).std()

        # Volatility ratio (short vs long term) — expansion/contraction
        if "volatility_10" in feat.columns and "volatility_50" in feat.columns:
            feat["vol_ratio_10_50"] = feat["volatility_10"] / feat["volatility_50"].replace(0, np.nan)

        # === 2. Candle Pattern Features ===
        feat["candle_body"] = (feat["close"] - feat["open"]) / feat["open"]
        feat["candle_body_abs"] = abs(feat["close"] - feat["open"]) / feat["open"]
        feat["upper_shadow"] = (feat["high"] - feat[["open", "close"]].max(axis=1)) / feat["open"]
        feat["lower_shadow"] = (feat[["open", "close"]].min(axis=1) - feat["low"]) / feat["open"]
        feat["candle_range"] = (feat["high"] - feat["low"]) / feat["open"]

        # Doji detection (tiny body, long shadows)
        feat["is_doji"] = (feat["candle_body_abs"] < feat["candle_range"] * 0.1).astype(int)

        # Hammer detection (long lower shadow, small body at top)
        feat["is_hammer"] = (
            (feat["lower_shadow"] > feat["candle_body_abs"] * 2) &
            (feat["upper_shadow"] < feat["candle_body_abs"])
        ).astype(int)

        # Shooting star
        feat["is_shooting_star"] = (
            (feat["upper_shadow"] > feat["candle_body_abs"] * 2) &
            (feat["lower_shadow"] < feat["candle_body_abs"])
        ).astype(int)

        # Engulfing pattern (current candle body > previous)
        prev_body = feat["candle_body_abs"].shift(1)
        feat["is_bullish_engulfing"] = (
            (feat["candle_body"] > 0) &
            (feat["candle_body_abs"] > prev_body) &
            (feat["candle_body"].shift(1) < 0)
        ).astype(int)
        feat["is_bearish_engulfing"] = (
            (feat["candle_body"] < 0) &
            (feat["candle_body_abs"] > prev_body) &
            (feat["candle_body"].shift(1) > 0)
        ).astype(int)

        # Consecutive direction
        feat["bullish_streak"] = self._streak(feat["candle_body"] > 0)
        feat["bearish_streak"] = self._streak(feat["candle_body"] < 0)

        # === 3. Indicator-derived Features ===
        # Bollinger Band features
        if "bb_upper" in feat.columns and "bb_lower" in feat.columns:
            bb_range = feat["bb_upper"] - feat["bb_lower"]
            feat["bb_position"] = (feat["close"] - feat["bb_lower"]) / bb_range.replace(0, np.nan)
            feat["bb_width"] = bb_range / feat["bb_middle"].replace(0, np.nan) if "bb_middle" in feat.columns else 0
            feat["bb_squeeze"] = (feat["bb_width"] < feat["bb_width"].rolling(50).quantile(0.1)).astype(int) if "bb_width" in feat.columns else 0

        # Price vs SMAs
        for ma_col, label in [("sma_20", "20"), ("sma_50", "50"), ("sma_200", "200")]:
            if ma_col in feat.columns:
                feat[f"price_vs_sma{label}"] = (feat["close"] - feat[ma_col]) / feat[ma_col].replace(0, np.nan)
                feat[f"sma{label}_slope"] = feat[ma_col].pct_change(5)

        # SMA crossovers
        if "sma_20" in feat.columns and "sma_50" in feat.columns:
            feat["sma_20_50_cross"] = (feat["sma_20"] - feat["sma_50"]) / feat["sma_50"].replace(0, np.nan)
            feat["golden_cross"] = (
                (feat["sma_20"] > feat["sma_50"]) &
                (feat["sma_20"].shift(1) <= feat["sma_50"].shift(1))
            ).astype(int)
            feat["death_cross"] = (
                (feat["sma_20"] < feat["sma_50"]) &
                (feat["sma_20"].shift(1) >= feat["sma_50"].shift(1))
            ).astype(int)

        if "ema_12" in feat.columns and "ema_26" in feat.columns:
            feat["ema_12_26_cross"] = (feat["ema_12"] - feat["ema_26"]) / feat["ema_26"].replace(0, np.nan)

        # RSI features
        if "rsi_14" in feat.columns:
            feat["rsi_change"] = feat["rsi_14"].diff()
            feat["rsi_overbought"] = (feat["rsi_14"] > 70).astype(int)
            feat["rsi_oversold"] = (feat["rsi_14"] < 30).astype(int)
            feat["rsi_zone"] = pd.cut(
                feat["rsi_14"], bins=[0, 20, 30, 45, 55, 70, 80, 100],
                labels=False, include_lowest=True
            )
            # RSI divergence proxy: price making new high but RSI isn't
            feat["rsi_bearish_div"] = (
                (feat["close"] > feat["close"].shift(5)) &
                (feat["rsi_14"] < feat["rsi_14"].shift(5))
            ).astype(int)
            feat["rsi_bullish_div"] = (
                (feat["close"] < feat["close"].shift(5)) &
                (feat["rsi_14"] > feat["rsi_14"].shift(5))
            ).astype(int)

        # MACD features
        if "macd_histogram" in feat.columns:
            feat["macd_hist_change"] = feat["macd_histogram"].diff()
            feat["macd_hist_positive"] = (feat["macd_histogram"] > 0).astype(int)
            feat["macd_cross_up"] = (
                (feat["macd_histogram"] > 0) &
                (feat["macd_histogram"].shift(1) <= 0)
            ).astype(int)
            feat["macd_cross_down"] = (
                (feat["macd_histogram"] < 0) &
                (feat["macd_histogram"].shift(1) >= 0)
            ).astype(int)

        # ADX features
        if "adx" in feat.columns:
            feat["adx_trending"] = (feat["adx"] > 25).astype(int)
            feat["adx_strong_trend"] = (feat["adx"] > 40).astype(int)
            feat["adx_change"] = feat["adx"].diff(3)

        # ATR features
        if "atr_14" in feat.columns:
            feat["atr_pct"] = feat["atr_14"] / feat["close"]
            feat["atr_ratio"] = feat["atr_14"] / feat["atr_14"].rolling(50).mean().replace(0, np.nan)

        # === 4. Volume Dynamics ===
        feat["volume_sma_10"] = feat["volume"].rolling(10).mean()
        feat["volume_sma_20"] = feat["volume"].rolling(20).mean()
        feat["volume_ratio_10"] = feat["volume"] / feat["volume_sma_10"].replace(0, np.nan)
        feat["volume_ratio_20"] = feat["volume"] / feat["volume_sma_20"].replace(0, np.nan)
        feat["volume_change"] = feat["volume"].pct_change()
        feat["volume_trend"] = feat["volume"].rolling(10).mean() / feat["volume"].rolling(30).mean().replace(0, np.nan)

        # Volume-price relationship
        feat["volume_price_corr"] = feat["close"].pct_change().rolling(20).corr(feat["volume"].pct_change())

        # OBV features
        if "obv" in feat.columns:
            feat["obv_sma_20"] = feat["obv"].rolling(20).mean()
            feat["obv_trend"] = (feat["obv"] - feat["obv_sma_20"]) / feat["obv_sma_20"].replace(0, np.nan).abs()

        # === 5. Statistical Features ===
        feat["z_score_20"] = (
            (feat["close"] - feat["close"].rolling(20).mean())
            / feat["close"].rolling(20).std().replace(0, np.nan)
        )
        feat["z_score_50"] = (
            (feat["close"] - feat["close"].rolling(50).mean())
            / feat["close"].rolling(50).std().replace(0, np.nan)
        )

        # Skewness and kurtosis of returns
        feat["returns_skew_20"] = feat["close"].pct_change().rolling(20).skew()
        feat["returns_kurtosis_20"] = feat["close"].pct_change().rolling(20).kurt()

        # Hurst exponent approximation (mean reverting < 0.5, trending > 0.5)
        feat["hurst_approx"] = self._rolling_hurst(feat["close"], window=50)

        # Distance from recent high/low
        feat["dist_from_20_high"] = (feat["close"] - feat["high"].rolling(20).max()) / feat["close"]
        feat["dist_from_20_low"] = (feat["close"] - feat["low"].rolling(20).min()) / feat["close"]

        # === 6. Lag Features ===
        for lag in [1, 2, 3, 5, 10]:
            feat[f"returns_lag_{lag}"] = feat["returns_1"].shift(lag) if "returns_1" in feat.columns else 0
            feat[f"volume_ratio_lag_{lag}"] = feat["volume_ratio_10"].shift(lag) if "volume_ratio_10" in feat.columns else 0
            if "rsi_14" in feat.columns:
                feat[f"rsi_lag_{lag}"] = feat["rsi_14"].shift(lag)

        # === 7. Target Variable ===
        future_return = feat["close"].shift(-self.PREDICTION_HORIZON) / feat["close"] - 1
        feat["target"] = (future_return > 0).astype(int)
        feat["future_return"] = future_return

        n_features = len([c for c in feat.columns if c not in ["open", "high", "low", "close", "volume", "target", "future_return"]])
        logger.info(f"v2 Features built: {n_features} features, {len(feat)} rows")
        return feat

    def get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """Get the list of feature column names (excluding target and raw OHLCV)."""
        exclude = {"open", "high", "low", "close", "volume", "target", "future_return"}
        return [col for col in df.columns if col not in exclude and not df[col].isna().all()]

    def prepare_train_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Prepare X (features) and y (target) for training.
        Drops rows with NaN values.

        Returns: (X, y, feature_names)
        """
        feature_cols = self.get_feature_columns(df)
        clean = df[feature_cols + ["target"]].dropna()

        X = clean[feature_cols].values
        y = clean["target"].values

        logger.info(f"Training data prepared: {X.shape[0]} samples, {X.shape[1]} features")
        return X, y, feature_cols

    def inject_external_features(
        self,
        df: pd.DataFrame,
        sentiment_features: Optional[Dict[str, float]] = None,
        regime_features: Optional[Dict[str, float]] = None,
        mtf_features: Optional[Dict[str, float]] = None,
    ) -> pd.DataFrame:
        """
        Inject external features (sentiment, regime, MTF) into the feature DataFrame.
        These are constant for the current analysis window but provide macro context.
        """
        if sentiment_features:
            for key, val in sentiment_features.items():
                df[key] = val

        if regime_features:
            for key, val in regime_features.items():
                df[key] = val

        if mtf_features:
            for key, val in mtf_features.items():
                df[key] = val

        return df

    # === Helper Methods ===

    @staticmethod
    def _streak(condition: pd.Series) -> pd.Series:
        """Count consecutive True values in a boolean series."""
        groups = (~condition).cumsum()
        return condition.groupby(groups).cumsum()

    @staticmethod
    def _rolling_hurst(series: pd.Series, window: int = 50) -> pd.Series:
        """
        Approximate the Hurst exponent using R/S analysis over rolling windows.
        H < 0.5: mean-reverting
        H = 0.5: random walk
        H > 0.5: trending
        """
        def hurst_rs(x):
            if len(x) < 20:
                return np.nan
            try:
                returns = np.diff(np.log(x))
                if len(returns) < 2:
                    return np.nan
                mean_r = np.mean(returns)
                deviations = np.cumsum(returns - mean_r)
                r = np.max(deviations) - np.min(deviations)
                s = np.std(returns)
                if s == 0 or r == 0:
                    return 0.5
                return np.log(r / s) / np.log(len(returns))
            except Exception:
                return np.nan

        return series.rolling(window).apply(hurst_rs, raw=True)
