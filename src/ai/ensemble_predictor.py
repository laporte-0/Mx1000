"""
Mx1000 - Ensemble AI Predictor (v2)
Combines multiple ML models for more robust predictions:
- XGBoost (gradient boosting — strong on tabular data)
- Random Forest (bagging — reduces overfitting)
- LightGBM (fast gradient boosting — handles large feature sets)

Uses soft-voting ensemble: each model's probability is averaged.
Includes walk-forward validation (more realistic than simple CV).
"""

import os
import numpy as np
import pandas as pd
from typing import Optional, Dict, List, Tuple
from datetime import datetime
from loguru import logger

from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
import joblib

from src.data.models import PredictionResult
from src.ai.features_v2 import FeatureEngineerV2

# Try to import LightGBM (optional — falls back to extra RF if not available)
try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False
    logger.info("LightGBM not installed — using XGBoost + RandomForest only")


class EnsemblePredictor:
    """
    Ensemble AI model that combines multiple classifiers for more reliable
    price direction prediction.

    Architecture:
    - XGBoost: Captures complex non-linear patterns in indicators
    - Random Forest: Provides diversity and reduces overfitting
    - LightGBM: Fast and efficient, handles many features well

    The final prediction is a soft-vote (averaged probabilities) of all models.
    This is more stable than any single model.
    """

    MODEL_DIR = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "models"
    )

    def __init__(self):
        self.ensemble = None
        self.scaler = StandardScaler()
        self.feature_engineer = FeatureEngineerV2()
        self.feature_names: List[str] = []
        self.last_trained: Optional[datetime] = None
        self.training_metrics: Dict = {}

        os.makedirs(self.MODEL_DIR, exist_ok=True)

    def _build_ensemble(self) -> VotingClassifier:
        """Build the ensemble of models."""
        estimators = [
            (
                "xgb",
                XGBClassifier(
                    n_estimators=300,
                    max_depth=5,
                    learning_rate=0.03,
                    subsample=0.8,
                    colsample_bytree=0.7,
                    min_child_weight=5,
                    reg_alpha=0.5,
                    reg_lambda=2.0,
                    gamma=0.1,
                    random_state=42,
                    use_label_encoder=False,
                    eval_metric="logloss",
                    verbosity=0,
                ),
            ),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=8,
                    min_samples_split=10,
                    min_samples_leaf=5,
                    max_features="sqrt",
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]

        if HAS_LGBM:
            estimators.append(
                (
                    "lgbm",
                    LGBMClassifier(
                        n_estimators=300,
                        max_depth=6,
                        learning_rate=0.03,
                        subsample=0.8,
                        colsample_bytree=0.7,
                        min_child_weight=5,
                        reg_alpha=0.5,
                        reg_lambda=2.0,
                        random_state=42,
                        verbose=-1,
                    ),
                )
            )
        else:
            # Extra RF with different params for diversity
            estimators.append(
                (
                    "rf2",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=12,
                        min_samples_split=5,
                        min_samples_leaf=3,
                        max_features=0.5,
                        random_state=123,
                        n_jobs=-1,
                    ),
                )
            )

        return VotingClassifier(
            estimators=estimators,
            voting="soft",  # Average probabilities rather than hard vote
            n_jobs=-1,
        )

    def train(self, df: pd.DataFrame, pair: str = "") -> Dict:
        """
        Train the ensemble model using walk-forward validation.

        Args:
            df: OHLCV DataFrame with computed indicators
            pair: Trading pair name

        Returns:
            Dict with comprehensive training metrics
        """
        logger.info(f"Training ensemble model for {pair}...")

        # Build features
        feat_df = self.feature_engineer.build_features(df)
        X, y, feature_names = self.feature_engineer.prepare_train_data(feat_df)
        self.feature_names = feature_names

        if len(X) < 200:
            logger.warning(
                f"Only {len(X)} samples — need 500+ for reliable ensemble training. "
                f"Use fetch_ohlcv_extended() for more data."
            )

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Walk-forward cross-validation
        n_splits = min(5, max(2, len(X) // 100))
        tscv = TimeSeriesSplit(n_splits=n_splits)

        fold_metrics = []
        per_model_metrics = {"xgb": [], "rf": []}
        if HAS_LGBM:
            per_model_metrics["lgbm"] = []
        else:
            per_model_metrics["rf2"] = []

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X_scaled)):
            X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            # Train individual models to get per-model metrics
            individual_models = self._build_ensemble()
            individual_models.fit(X_train, y_train)

            # Ensemble prediction
            val_pred = individual_models.predict(X_val)
            val_proba = individual_models.predict_proba(X_val)

            acc = accuracy_score(y_val, val_pred)
            f1 = f1_score(y_val, val_pred, zero_division=0)
            prec = precision_score(y_val, val_pred, zero_division=0)
            rec = recall_score(y_val, val_pred, zero_division=0)

            fold_metrics.append({
                "accuracy": acc,
                "f1": f1,
                "precision": prec,
                "recall": rec,
            })

            # Per-model metrics
            for name, model in individual_models.named_estimators_.items():
                model_pred = model.predict(X_val)
                model_acc = accuracy_score(y_val, model_pred)
                per_model_metrics[name].append(model_acc)

            logger.info(
                f"  Fold {fold + 1}: acc={acc:.4f}, f1={f1:.4f}, "
                f"prec={prec:.4f}, rec={rec:.4f}"
            )

        # Train final ensemble on ALL data
        self.ensemble = self._build_ensemble()
        self.ensemble.fit(X_scaled, y)
        self.last_trained = datetime.now()

        # Compute feature importance (average across tree-based models)
        importance = self._compute_feature_importance(feature_names)

        # Save model
        self._save_model(self._model_path(pair))

        # Compile metrics
        self.training_metrics = {
            "ensemble_accuracy": round(np.mean([m["accuracy"] for m in fold_metrics]), 4),
            "ensemble_accuracy_std": round(np.std([m["accuracy"] for m in fold_metrics]), 4),
            "ensemble_f1": round(np.mean([m["f1"] for m in fold_metrics]), 4),
            "ensemble_precision": round(np.mean([m["precision"] for m in fold_metrics]), 4),
            "ensemble_recall": round(np.mean([m["recall"] for m in fold_metrics]), 4),
            "per_model_accuracy": {
                name: round(np.mean(scores), 4)
                for name, scores in per_model_metrics.items()
            },
            "n_folds": n_splits,
            "total_samples": len(X),
            "num_features": len(feature_names),
            "top_features": {k: round(float(v), 4) for k, v in importance.items()},
            "trained_at": self.last_trained.isoformat(),
            "models": list(per_model_metrics.keys()),
        }

        logger.info(
            f"Ensemble trained | Accuracy: {self.training_metrics['ensemble_accuracy']:.2%} "
            f"(±{self.training_metrics['ensemble_accuracy_std']:.2%}) | "
            f"F1: {self.training_metrics['ensemble_f1']:.4f} | "
            f"Samples: {len(X)}"
        )
        for name, acc in self.training_metrics["per_model_accuracy"].items():
            logger.info(f"  {name}: {acc:.2%}")

        return self.training_metrics

    def predict(
        self, df: pd.DataFrame, pair: str = "", timeframe: str = ""
    ) -> PredictionResult:
        """
        Make a prediction using the ensemble model.

        Returns:
            PredictionResult with direction, confidence, and model agreement
        """
        if self.ensemble is None:
            model_path = self._model_path(pair)
            if os.path.exists(model_path):
                self._load_model(model_path)
            else:
                logger.warning("No trained ensemble model — training now...")
                self.train(df, pair)

        # Build features for latest data
        feat_df = self.feature_engineer.build_features(df)
        feature_cols = self.feature_engineer.get_feature_columns(feat_df)

        # Use only features the model was trained on
        common_features = [f for f in self.feature_names if f in feature_cols]
        if not common_features:
            common_features = feature_cols

        latest = feat_df[common_features].iloc[-1:].fillna(0)
        X = self.scaler.transform(latest.values)

        # Ensemble prediction
        prediction = self.ensemble.predict(X)[0]
        probabilities = self.ensemble.predict_proba(X)[0]
        confidence = float(max(probabilities))

        # Per-model predictions for agreement check
        per_model_preds = {}
        for name, model in self.ensemble.named_estimators_.items():
            model_pred = model.predict(X)[0]
            model_proba = model.predict_proba(X)[0]
            per_model_preds[name] = {
                "direction": "UP" if model_pred == 1 else "DOWN",
                "confidence": round(float(max(model_proba)), 4),
            }

        # Model agreement
        up_votes = sum(1 for m in per_model_preds.values() if m["direction"] == "UP")
        total_models = len(per_model_preds)
        agreement = max(up_votes, total_models - up_votes) / total_models

        # Adjust confidence by agreement
        adjusted_confidence = confidence * agreement

        # Direction
        if prediction == 1:
            direction = "UP"
            predicted_change = adjusted_confidence * 2.5
        else:
            direction = "DOWN"
            predicted_change = -adjusted_confidence * 2.5

        # If models strongly disagree, flag as uncertain
        if agreement < 0.6:
            adjusted_confidence *= 0.5
            direction = "SIDEWAYS"
            predicted_change = 0

        # Feature importance for this prediction
        importance = self._compute_feature_importance(common_features)

        result = PredictionResult(
            pair=pair,
            timeframe=timeframe,
            predicted_direction=direction,
            predicted_change_pct=round(predicted_change, 2),
            confidence=round(adjusted_confidence, 4),
            features_importance={k: round(v, 4) for k, v in importance.items()},
        )

        logger.info(
            f"Ensemble prediction for {pair}: {direction} "
            f"(confidence: {adjusted_confidence:.2%}, agreement: {agreement:.0%}) | "
            f"Models: {per_model_preds}"
        )
        return result

    def _compute_feature_importance(self, feature_names: List[str]) -> Dict[str, float]:
        """Average feature importance across all tree-based models in the ensemble."""
        if self.ensemble is None:
            return {}

        importance_sum = np.zeros(len(feature_names))
        n_models = 0

        for name, model in self.ensemble.named_estimators_.items():
            if hasattr(model, "feature_importances_"):
                imp = model.feature_importances_
                if len(imp) == len(feature_names):
                    importance_sum += imp
                    n_models += 1

        if n_models == 0:
            return {}

        avg_importance = importance_sum / n_models
        return dict(
            sorted(
                zip(feature_names, avg_importance),
                key=lambda x: x[1],
                reverse=True,
            )[:20]
        )

    def _model_path(self, pair: str) -> str:
        safe_pair = pair.replace("/", "_").lower()
        return os.path.join(self.MODEL_DIR, f"ensemble_{safe_pair}.joblib")

    def _save_model(self, path: str):
        data = {
            "ensemble": self.ensemble,
            "scaler": self.scaler,
            "feature_names": self.feature_names,
            "last_trained": self.last_trained,
            "training_metrics": self.training_metrics,
        }
        joblib.dump(data, path)
        logger.info(f"Ensemble model saved to {path}")

    def _load_model(self, path: str):
        data = joblib.load(path)
        self.ensemble = data["ensemble"]
        self.scaler = data["scaler"]
        self.feature_names = data["feature_names"]
        self.last_trained = data["last_trained"]
        self.training_metrics = data.get("training_metrics", {})
        logger.info(f"Ensemble model loaded from {path} (trained: {self.last_trained})")
