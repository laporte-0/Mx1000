"""
Mx1000 - Feature Engineering
Transforms raw OHLCV + indicator data into ML-ready features.
"""

import pandas as pd
import numpy as np
from loguru import logger


class FeatureEngineer:
    """
    Builds the feature matrix for the ML model.
    
    Features include:
    - Technical indicators (RSI, MACD, BB, etc.)
    - Price action patterns (candle patterns, momentum)
    - Statistical features (returns, volatility, z-scores)
    - Lag features (look-back windows)
    """

    # How many future candles to look ahead for the label
    PREDICTION_HORIZON = 5

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Build the full feature matrix from OHLCV + indicator data.
        
        Args:
            df: DataFrame with OHLCV and computed indicators
            
        Returns:
            DataFrame with all features + target column
        """
        logger.info("Building ML features...")
        feat = df.copy()

        # === Price Action Features ===
        feat["returns_1"] = feat["close"].pct_change(1)
        feat["returns_3"] = feat["close"].pct_change(3)
        feat["returns_5"] = feat["close"].pct_change(5)
        feat["returns_10"] = feat["close"].pct_change(10)

        feat["log_return"] = np.log(feat["close"] / feat["close"].shift(1))
        feat["volatility_10"] = feat["returns_1"].rolling(10).std()
        feat["volatility_20"] = feat["returns_1"].rolling(20).std()

        # === Candle Features ===
        feat["candle_body"] = (feat["close"] - feat["open"]) / feat["open"]
        feat["candle_upper_shadow"] = (feat["high"] - feat[["open", "close"]].max(axis=1)) / feat["open"]
        feat["candle_lower_shadow"] = (feat[["open", "close"]].min(axis=1) - feat["low"]) / feat["open"]
        feat["candle_range"] = (feat["high"] - feat["low"]) / feat["open"]

        # === Price Position Features ===
        if "bb_upper" in feat.columns and "bb_lower" in feat.columns:
            bb_range = feat["bb_upper"] - feat["bb_lower"]
            feat["bb_position"] = (feat["close"] - feat["bb_lower"]) / bb_range.replace(0, np.nan)

        if "sma_20" in feat.columns:
            feat["price_vs_sma20"] = (feat["close"] - feat["sma_20"]) / feat["sma_20"]
        if "sma_50" in feat.columns:
            feat["price_vs_sma50"] = (feat["close"] - feat["sma_50"]) / feat["sma_50"]
        if "sma_200" in feat.columns:
            feat["price_vs_sma200"] = (feat["close"] - feat["sma_200"]) / feat["sma_200"]

        # === SMA Cross Features ===
        if "sma_20" in feat.columns and "sma_50" in feat.columns:
            feat["sma_20_50_cross"] = (feat["sma_20"] - feat["sma_50"]) / feat["sma_50"]
        if "ema_12" in feat.columns and "ema_26" in feat.columns:
            feat["ema_12_26_cross"] = (feat["ema_12"] - feat["ema_26"]) / feat["ema_26"]

        # === Volume Features ===
        feat["volume_sma_10"] = feat["volume"].rolling(10).mean()
        feat["volume_ratio"] = feat["volume"] / feat["volume_sma_10"].replace(0, np.nan)
        feat["volume_change"] = feat["volume"].pct_change()

        # === Momentum Features ===
        if "rsi_14" in feat.columns:
            feat["rsi_change"] = feat["rsi_14"].diff()
            feat["rsi_overbought"] = (feat["rsi_14"] > 70).astype(int)
            feat["rsi_oversold"] = (feat["rsi_14"] < 30).astype(int)

        if "macd_histogram" in feat.columns:
            feat["macd_hist_change"] = feat["macd_histogram"].diff()

        # === Statistical Features ===
        feat["z_score_20"] = (
            (feat["close"] - feat["close"].rolling(20).mean())
            / feat["close"].rolling(20).std().replace(0, np.nan)
        )

        # === Lag Features (look-back) ===
        for lag in [1, 2, 3, 5]:
            if "rsi_14" in feat.columns:
                feat[f"rsi_lag_{lag}"] = feat["rsi_14"].shift(lag)
            feat[f"returns_lag_{lag}"] = feat["returns_1"].shift(lag)
            feat[f"volume_ratio_lag_{lag}"] = feat["volume_ratio"].shift(lag)

        # === Target Variable ===
        # 1 = price goes UP in next N candles, 0 = price goes DOWN
        future_return = feat["close"].shift(-self.PREDICTION_HORIZON) / feat["close"] - 1
        feat["target"] = (future_return > 0).astype(int)

        # Also store the actual future return for regression tasks
        feat["future_return"] = future_return

        logger.info(f"Features built: {len(feat.columns)} columns, {len(feat)} rows")
        return feat

    def get_feature_columns(self, df: pd.DataFrame) -> list:
        """Get the list of feature column names (excluding target and raw OHLCV)."""
        exclude = [
            "open", "high", "low", "close", "volume",
            "target", "future_return",
        ]
        return [col for col in df.columns if col not in exclude and not df[col].isna().all()]

    def prepare_train_data(self, df: pd.DataFrame):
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
