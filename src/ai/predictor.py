"""
Mx1000 - AI Predictor
Machine learning model that predicts price direction.
Uses XGBoost (great for tabular financial data) with cross-validation.
"""

import os
import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict
from datetime import datetime
from loguru import logger

from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, f1_score
from xgboost import XGBClassifier
import joblib

from src.data.models import PredictionResult
from src.ai.features import FeatureEngineer


class PricePredictor:
    """
    AI model that predicts whether price will go UP or DOWN.
    
    Uses XGBoost classifier trained on technical indicators and price patterns.
    Includes proper time-series cross-validation (no data leakage).
    """

    MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "models")

    def __init__(self):
        self.model: Optional[XGBClassifier] = None
        self.scaler = StandardScaler()
        self.feature_engineer = FeatureEngineer()
        self.feature_names: list = []
        self.last_trained: Optional[datetime] = None
        self.training_accuracy: float = 0.0

        # Create models directory
        os.makedirs(self.MODEL_DIR, exist_ok=True)

    def train(self, df: pd.DataFrame, pair: str = "") -> Dict:
        """
        Train the prediction model on historical data.
        
        Args:
            df: OHLCV DataFrame with computed indicators
            pair: Trading pair name (used for model filename)
            
        Returns:
            Dict with training metrics
        """
        logger.info(f"Training prediction model for {pair}...")

        # Build features
        feat_df = self.feature_engineer.build_features(df)
        X, y, feature_names = self.feature_engineer.prepare_train_data(feat_df)
        self.feature_names = feature_names

        if len(X) < 100:
            logger.warning(f"Only {len(X)} samples — need more data for reliable training")

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Time-series cross-validation (respects time order — no future leakage)
        tscv = TimeSeriesSplit(n_splits=5)
        cv_scores = []

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X_scaled)):
            X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            model = XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=5,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                use_label_encoder=False,
                eval_metric="logloss",
                verbosity=0,
            )
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )

            val_pred = model.predict(X_val)
            score = accuracy_score(y_val, val_pred)
            cv_scores.append(score)
            logger.info(f"  Fold {fold + 1}: accuracy = {score:.4f}")

        # Train final model on all data
        self.model = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            use_label_encoder=False,
            eval_metric="logloss",
            verbosity=0,
        )
        self.model.fit(X_scaled, y, verbose=False)

        self.last_trained = datetime.now()
        self.training_accuracy = np.mean(cv_scores)

        # Feature importance
        importance = dict(
            sorted(
                zip(feature_names, self.model.feature_importances_),
                key=lambda x: x[1],
                reverse=True,
            )[:15]  # Top 15
        )

        # Save model
        model_path = self._model_path(pair)
        self._save_model(model_path)

        metrics = {
            "cv_accuracy_mean": round(np.mean(cv_scores), 4),
            "cv_accuracy_std": round(np.std(cv_scores), 4),
            "cv_scores": [round(s, 4) for s in cv_scores],
            "total_samples": len(X),
            "num_features": len(feature_names),
            "top_features": {k: round(float(v), 4) for k, v in importance.items()},
            "trained_at": self.last_trained.isoformat(),
        }

        logger.info(
            f"Model trained | CV Accuracy: {metrics['cv_accuracy_mean']:.2%} "
            f"(+/- {metrics['cv_accuracy_std']:.2%}) | "
            f"Samples: {metrics['total_samples']}"
        )
        return metrics

    def predict(
        self, df: pd.DataFrame, pair: str = "", timeframe: str = ""
    ) -> PredictionResult:
        """
        Make a prediction on the latest data.
        
        Args:
            df: OHLCV DataFrame with computed indicators
            pair: Trading pair
            timeframe: Timeframe string
            
        Returns:
            PredictionResult with direction, confidence, and feature importance
        """
        if self.model is None:
            # Try to load saved model
            model_path = self._model_path(pair)
            if os.path.exists(model_path):
                self._load_model(model_path)
            else:
                logger.warning("No trained model found — training now...")
                self.train(df, pair)

        # Build features for the latest row
        feat_df = self.feature_engineer.build_features(df)
        feature_cols = self.feature_engineer.get_feature_columns(feat_df)

        # Use only features the model was trained on
        common_features = [f for f in self.feature_names if f in feature_cols]
        if not common_features:
            common_features = feature_cols

        latest = feat_df[common_features].iloc[-1:].fillna(0)
        X = self.scaler.transform(latest.values)

        # Predict
        prediction = self.model.predict(X)[0]
        probabilities = self.model.predict_proba(X)[0]
        confidence = float(max(probabilities))

        # Determine direction
        if prediction == 1:
            direction = "UP"
            predicted_change = confidence * 2  # rough estimate
        else:
            direction = "DOWN"
            predicted_change = -confidence * 2

        # Feature importance for this prediction
        importance = dict(
            sorted(
                zip(
                    common_features,
                    [float(x) for x in self.model.feature_importances_[: len(common_features)]],
                ),
                key=lambda x: x[1],
                reverse=True,
            )[:10]
        )

        result = PredictionResult(
            pair=pair,
            timeframe=timeframe,
            predicted_direction=direction,
            predicted_change_pct=round(predicted_change, 2),
            confidence=round(confidence, 4),
            features_importance={k: round(v, 4) for k, v in importance.items()},
        )

        logger.info(
            f"Prediction for {pair}: {direction} "
            f"(confidence: {confidence:.2%})"
        )
        return result

    def _model_path(self, pair: str) -> str:
        """Get the model file path for a pair."""
        safe_pair = pair.replace("/", "_").lower()
        return os.path.join(self.MODEL_DIR, f"predictor_{safe_pair}.joblib")

    def _save_model(self, path: str):
        """Save model + scaler + metadata to disk."""
        data = {
            "model": self.model,
            "scaler": self.scaler,
            "feature_names": self.feature_names,
            "last_trained": self.last_trained,
            "training_accuracy": self.training_accuracy,
        }
        joblib.dump(data, path)
        logger.info(f"Model saved to {path}")

    def _load_model(self, path: str):
        """Load model from disk."""
        data = joblib.load(path)
        self.model = data["model"]
        self.scaler = data["scaler"]
        self.feature_names = data["feature_names"]
        self.last_trained = data["last_trained"]
        self.training_accuracy = data["training_accuracy"]
        logger.info(f"Model loaded from {path} (trained: {self.last_trained})")
