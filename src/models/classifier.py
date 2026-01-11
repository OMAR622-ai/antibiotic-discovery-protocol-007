"""
Classification Model Module

Defines the Random Forest classifier and other models for antibiotic prediction.
"""

import json
import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV

from src.utils.logger import get_logger, LoggerMixin
from src.utils.helpers import ensure_dir, get_timestamp

logger = get_logger(__name__)


class BaseClassifier(ABC, LoggerMixin):
    """Abstract base class for antibiotic classifiers."""
    
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseClassifier":
        """Fit the model."""
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict classes."""
        pass
    
    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        pass
    
    @abstractmethod
    def save(self, path: Union[str, Path]) -> Path:
        """Save model to file."""
        pass
    
    @classmethod
    @abstractmethod
    def load(cls, path: Union[str, Path]) -> "BaseClassifier":
        """Load model from file."""
        pass


class AntibioticRandomForest(BaseClassifier):
    """
    Random Forest classifier for antibiotic prediction.
    
    Optimized for BGC classification with interpretable feature importance.
    """
    
    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: Optional[int] = 20,
        min_samples_split: int = 5,
        min_samples_leaf: int = 2,
        max_features: Union[str, float] = "sqrt",
        class_weight: Union[str, Dict] = "balanced",
        bootstrap: bool = True,
        oob_score: bool = True,
        random_state: int = 42,
        n_jobs: int = -1,
        verbose: int = 0,
        calibrate: bool = False
    ):
        """
        Initialize Random Forest classifier.
        
        Args:
            n_estimators: Number of trees
            max_depth: Maximum tree depth
            min_samples_split: Minimum samples to split node
            min_samples_leaf: Minimum samples in leaf
            max_features: Features to consider for splits
            class_weight: Class weights for imbalanced data
            bootstrap: Whether to use bootstrap samples
            oob_score: Whether to compute OOB score
            random_state: Random seed
            n_jobs: Number of parallel jobs
            verbose: Verbosity level
            calibrate: Whether to calibrate probabilities
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.class_weight = class_weight
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.calibrate = calibrate
        
        self._model = None
        self._calibrated_model = None
        self._feature_names = None
        self._is_fitted = False
        
        self._init_model()
        
        self.logger.info(
            f"Initialized Random Forest with {n_estimators} trees, "
            f"max_depth={max_depth}"
        )
    
    def _init_model(self) -> None:
        """Initialize the sklearn model."""
        self._model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            class_weight=self.class_weight,
            bootstrap=self.bootstrap,
            oob_score=self.oob_score,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbose=self.verbose
        )
    
    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        feature_names: Optional[List[str]] = None
    ) -> "AntibioticRandomForest":
        """
        Fit the Random Forest model.
        
        Args:
            X: Feature matrix
            y: Target labels
            feature_names: Optional feature names
            
        Returns:
            Self
        """
        self.logger.info(f"Training Random Forest on {X.shape[0]} samples")
        
        # Store feature names
        if isinstance(X, pd.DataFrame):
            self._feature_names = X.columns.tolist()
            X = X.values
        elif feature_names is not None:
            self._feature_names = feature_names
        
        if isinstance(y, pd.Series):
            y = y.values
        
        # Fit model
        self._model.fit(X, y)
        
        # Calibrate if requested
        if self.calibrate:
            self.logger.info("Calibrating probability estimates")
            self._calibrated_model = CalibratedClassifierCV(
                self._model,
                method="isotonic",
                cv="prefit"
            )
            self._calibrated_model.fit(X, y)
        
        self._is_fitted = True
        
        # Log OOB score if available
        if self.oob_score and hasattr(self._model, "oob_score_"):
            self.logger.info(f"OOB Score: {self._model.oob_score_:.4f}")
        
        return self
    
    def predict(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """
        Predict class labels.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predicted labels
        """
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before prediction")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        return self._model.predict(X)
    
    def predict_proba(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """
        Predict class probabilities.
        
        Args:
            X: Feature matrix
            
        Returns:
            Class probabilities (n_samples, n_classes)
        """
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before prediction")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        if self._calibrated_model is not None:
            return self._calibrated_model.predict_proba(X)
        
        return self._model.predict_proba(X)
    
    def get_feature_importance(
        self,
        method: str = "impurity",
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        n_repeats: int = 10
    ) -> pd.DataFrame:
        """
        Get feature importance scores.
        
        Args:
            method: "impurity" (default) or "permutation"
            X: Feature matrix (required for permutation)
            y: Labels (required for permutation)
            n_repeats: Repeats for permutation importance
            
        Returns:
            DataFrame with feature importances
        """
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before getting importance")
        
        if method == "impurity":
            importances = self._model.feature_importances_
            std = np.std([
                tree.feature_importances_
                for tree in self._model.estimators_
            ], axis=0)
            
        elif method == "permutation":
            if X is None or y is None:
                raise ValueError("X and y required for permutation importance")
            
            from sklearn.inspection import permutation_importance
            
            if isinstance(X, pd.DataFrame):
                X = X.values
            if isinstance(y, pd.Series):
                y = y.values
            
            result = permutation_importance(
                self._model, X, y,
                n_repeats=n_repeats,
                random_state=self.random_state,
                n_jobs=self.n_jobs
            )
            importances = result.importances_mean
            std = result.importances_std
            
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Create DataFrame
        feature_names = self._feature_names or [
            f"feature_{i}" for i in range(len(importances))
        ]
        
        df = pd.DataFrame({
            "feature": feature_names,
            "importance": importances,
            "std": std
        })
        
        return df.sort_values("importance", ascending=False)
    
    def get_params(self) -> Dict[str, Any]:
        """Get model parameters."""
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "class_weight": self.class_weight,
            "bootstrap": self.bootstrap,
            "oob_score": self.oob_score,
            "random_state": self.random_state,
            "calibrate": self.calibrate
        }
    
    def set_params(self, **params) -> "AntibioticRandomForest":
        """Set model parameters."""
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)
        
        self._init_model()
        self._is_fitted = False
        
        return self
    
    def save(self, path: Union[str, Path]) -> Path:
        """
        Save model to file.
        
        Args:
            path: Output path
            
        Returns:
            Path to saved file
        """
        path = Path(path)
        ensure_dir(path.parent)
        
        state = {
            "model": self._model,
            "calibrated_model": self._calibrated_model,
            "feature_names": self._feature_names,
            "params": self.get_params(),
            "is_fitted": self._is_fitted,
            "timestamp": get_timestamp()
        }
        
        with open(path, "wb") as f:
            pickle.dump(state, f)
        
        self.logger.info(f"Saved model to {path}")
        
        return path
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> "AntibioticRandomForest":
        """
        Load model from file.
        
        Args:
            path: Path to saved model
            
        Returns:
            Loaded model
        """
        with open(path, "rb") as f:
            state = pickle.load(f)
        
        # Create instance with saved params
        model = cls(**state["params"])
        model._model = state["model"]
        model._calibrated_model = state["calibrated_model"]
        model._feature_names = state["feature_names"]
        model._is_fitted = state["is_fitted"]
        
        logger.info(f"Loaded model from {path}")
        
        return model
    
    def __repr__(self) -> str:
        return (
            f"AntibioticRandomForest(n_estimators={self.n_estimators}, "
            f"max_depth={self.max_depth}, fitted={self._is_fitted})"
        )


class AntibioticGradientBoosting(BaseClassifier):
    """
    Gradient Boosting classifier for antibiotic prediction.
    
    Alternative to Random Forest with potentially better performance.
    """
    
    def __init__(
        self,
        n_estimators: int = 200,
        learning_rate: float = 0.1,
        max_depth: int = 10,
        min_samples_split: int = 5,
        min_samples_leaf: int = 2,
        subsample: float = 0.8,
        random_state: int = 42,
        verbose: int = 0
    ):
        """
        Initialize Gradient Boosting classifier.
        
        Args:
            n_estimators: Number of boosting stages
            learning_rate: Learning rate
            max_depth: Maximum tree depth
            min_samples_split: Minimum samples to split
            min_samples_leaf: Minimum samples in leaf
            subsample: Fraction of samples for fitting
            random_state: Random seed
            verbose: Verbosity level
        """
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.random_state = random_state
        self.verbose = verbose
        
        self._model = GradientBoostingClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            subsample=subsample,
            random_state=random_state,
            verbose=verbose
        )
        
        self._feature_names = None
        self._is_fitted = False
        
        self.logger.info(
            f"Initialized Gradient Boosting with {n_estimators} estimators"
        )
    
    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        feature_names: Optional[List[str]] = None
    ) -> "AntibioticGradientBoosting":
        """Fit the model."""
        if isinstance(X, pd.DataFrame):
            self._feature_names = X.columns.tolist()
            X = X.values
        elif feature_names is not None:
            self._feature_names = feature_names
        
        if isinstance(y, pd.Series):
            y = y.values
        
        self._model.fit(X, y)
        self._is_fitted = True
        
        return self
    
    def predict(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Predict class labels."""
        if isinstance(X, pd.DataFrame):
            X = X.values
        return self._model.predict(X)
    
    def predict_proba(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Predict class probabilities."""
        if isinstance(X, pd.DataFrame):
            X = X.values
        return self._model.predict_proba(X)
    
    def save(self, path: Union[str, Path]) -> Path:
        """Save model to file."""
        path = Path(path)
        ensure_dir(path.parent)
        
        state = {
            "model": self._model,
            "feature_names": self._feature_names,
            "is_fitted": self._is_fitted
        }
        
        with open(path, "wb") as f:
            pickle.dump(state, f)
        
        return path
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> "AntibioticGradientBoosting":
        """Load model from file."""
        with open(path, "rb") as f:
            state = pickle.load(f)
        
        model = cls()
        model._model = state["model"]
        model._feature_names = state["feature_names"]
        model._is_fitted = state["is_fitted"]
        
        return model


def create_model(
    model_type: str = "random_forest",
    **kwargs
) -> BaseClassifier:
    """
    Factory function to create classifier models.
    
    Args:
        model_type: Type of model (random_forest, gradient_boosting)
        **kwargs: Model parameters
        
    Returns:
        Classifier instance
    """
    models = {
        "random_forest": AntibioticRandomForest,
        "gradient_boosting": AntibioticGradientBoosting
    }
    
    if model_type not in models:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return models[model_type](**kwargs)
