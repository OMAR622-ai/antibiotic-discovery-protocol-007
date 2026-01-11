"""
Data Preprocessing Module

Preprocesses feature matrices for model training.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    PowerTransformer
)
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold

from src.utils.logger import get_logger, LoggerMixin
from src.utils.helpers import ensure_dir

logger = get_logger(__name__)


class BGCPreprocessor(LoggerMixin):
    """
    Preprocessor for BGC feature matrices.
    
    Handles:
    - Missing value imputation
    - Feature scaling/normalization
    - Low variance feature removal
    - Feature selection
    """
    
    SCALERS = {
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
        "robust": RobustScaler,
        "power": PowerTransformer,
        "none": None
    }
    
    def __init__(
        self,
        normalization: str = "standard",
        handle_missing: str = "median",
        remove_low_variance: bool = True,
        variance_threshold: float = 0.01,
        feature_columns: Optional[List[str]] = None
    ):
        """
        Initialize preprocessor.
        
        Args:
            normalization: Scaling method (standard, minmax, robust, power, none)
            handle_missing: Missing value strategy (mean, median, zero, drop)
            remove_low_variance: Whether to remove low variance features
            variance_threshold: Variance threshold for feature removal
            feature_columns: Specific feature columns to process
        """
        self.normalization = normalization
        self.handle_missing = handle_missing
        self.remove_low_variance = remove_low_variance
        self.variance_threshold = variance_threshold
        self.feature_columns = feature_columns
        
        # Fitted transformers
        self._scaler = None
        self._imputer = None
        self._variance_selector = None
        self._selected_features = None
        self._is_fitted = False
        
        self.logger.info(
            f"Initialized preprocessor with normalization={normalization}, "
            f"handle_missing={handle_missing}"
        )
    
    def fit(self, X: pd.DataFrame) -> "BGCPreprocessor":
        """
        Fit preprocessor on training data.
        
        Args:
            X: Feature matrix
            
        Returns:
            Self
        """
        self.logger.info(f"Fitting preprocessor on {X.shape[0]} samples")
        
        # Determine feature columns
        if self.feature_columns is None:
            self.feature_columns = X.columns.tolist()
        
        X_work = X[self.feature_columns].copy()
        
        # Fit imputer for missing values
        if self.handle_missing != "drop":
            strategy = "median" if self.handle_missing == "median" else self.handle_missing
            if strategy == "zero":
                strategy = "constant"
                self._imputer = SimpleImputer(strategy=strategy, fill_value=0)
            else:
                self._imputer = SimpleImputer(strategy=strategy)
            self._imputer.fit(X_work)
            X_work = pd.DataFrame(
                self._imputer.transform(X_work),
                columns=self.feature_columns
            )
        
        # Fit variance threshold selector
        if self.remove_low_variance:
            self._variance_selector = VarianceThreshold(
                threshold=self.variance_threshold
            )
            self._variance_selector.fit(X_work)
            
            # Get selected feature names
            selected_mask = self._variance_selector.get_support()
            self._selected_features = [
                col for col, selected in zip(self.feature_columns, selected_mask)
                if selected
            ]
            
            n_removed = len(self.feature_columns) - len(self._selected_features)
            self.logger.info(f"Removed {n_removed} low-variance features")
            
            X_work = X_work[self._selected_features]
        else:
            self._selected_features = self.feature_columns
        
        # Fit scaler
        if self.normalization != "none" and self.normalization in self.SCALERS:
            scaler_class = self.SCALERS[self.normalization]
            if scaler_class is not None:
                self._scaler = scaler_class()
                self._scaler.fit(X_work)
        
        self._is_fitted = True
        self.logger.info(
            f"Preprocessor fitted: {len(self._selected_features)} features retained"
        )
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform feature matrix.
        
        Args:
            X: Feature matrix
            
        Returns:
            Transformed feature matrix
        """
        if not self._is_fitted:
            raise RuntimeError("Preprocessor must be fitted before transform")
        
        X_work = X[self.feature_columns].copy()
        
        # Handle missing values
        if self._imputer is not None:
            X_work = pd.DataFrame(
                self._imputer.transform(X_work),
                columns=self.feature_columns,
                index=X_work.index
            )
        
        # Select features
        X_work = X_work[self._selected_features]
        
        # Scale features
        if self._scaler is not None:
            X_work = pd.DataFrame(
                self._scaler.transform(X_work),
                columns=self._selected_features,
                index=X_work.index
            )
        
        return X_work
    
    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Fit and transform in one step.
        
        Args:
            X: Feature matrix
            
        Returns:
            Transformed feature matrix
        """
        self.fit(X)
        return self.transform(X)
    
    def inverse_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Inverse transform scaled features.
        
        Args:
            X: Scaled feature matrix
            
        Returns:
            Original scale feature matrix
        """
        if self._scaler is None:
            return X
        
        return pd.DataFrame(
            self._scaler.inverse_transform(X),
            columns=X.columns,
            index=X.index
        )
    
    def get_feature_names(self) -> List[str]:
        """Get list of selected feature names after preprocessing."""
        return self._selected_features or []
    
    def get_preprocessing_stats(self) -> Dict[str, Any]:
        """
        Get preprocessing statistics.
        
        Returns:
            Dictionary with preprocessing statistics
        """
        stats = {
            "normalization": self.normalization,
            "handle_missing": self.handle_missing,
            "remove_low_variance": self.remove_low_variance,
            "variance_threshold": self.variance_threshold,
            "n_features_input": len(self.feature_columns) if self.feature_columns else 0,
            "n_features_output": len(self._selected_features) if self._selected_features else 0,
            "is_fitted": self._is_fitted
        }
        
        if self._scaler is not None and hasattr(self._scaler, "mean_"):
            stats["feature_means"] = dict(
                zip(self._selected_features, self._scaler.mean_)
            )
            stats["feature_stds"] = dict(
                zip(self._selected_features, self._scaler.scale_)
            )
        
        return stats
    
    def save(self, output_path: Union[str, Path]) -> Path:
        """
        Save preprocessor configuration and state.
        
        Args:
            output_path: Output file path
            
        Returns:
            Path to saved file
        """
        import pickle
        
        output_path = Path(output_path)
        ensure_dir(output_path.parent)
        
        state = {
            "normalization": self.normalization,
            "handle_missing": self.handle_missing,
            "remove_low_variance": self.remove_low_variance,
            "variance_threshold": self.variance_threshold,
            "feature_columns": self.feature_columns,
            "selected_features": self._selected_features,
            "scaler": self._scaler,
            "imputer": self._imputer,
            "variance_selector": self._variance_selector,
            "is_fitted": self._is_fitted
        }
        
        with open(output_path, "wb") as f:
            pickle.dump(state, f)
        
        self.logger.info(f"Saved preprocessor to {output_path}")
        
        return output_path
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> "BGCPreprocessor":
        """
        Load preprocessor from file.
        
        Args:
            path: Path to saved preprocessor
            
        Returns:
            Loaded preprocessor
        """
        import pickle
        
        with open(path, "rb") as f:
            state = pickle.load(f)
        
        preprocessor = cls(
            normalization=state["normalization"],
            handle_missing=state["handle_missing"],
            remove_low_variance=state["remove_low_variance"],
            variance_threshold=state["variance_threshold"],
            feature_columns=state["feature_columns"]
        )
        
        preprocessor._selected_features = state["selected_features"]
        preprocessor._scaler = state["scaler"]
        preprocessor._imputer = state["imputer"]
        preprocessor._variance_selector = state["variance_selector"]
        preprocessor._is_fitted = state["is_fitted"]
        
        logger.info(f"Loaded preprocessor from {path}")
        
        return preprocessor


class FeaturePipeline(LoggerMixin):
    """
    Complete feature processing pipeline.
    
    Combines feature extraction and preprocessing into a single pipeline.
    """
    
    def __init__(
        self,
        extractor_config: Optional[Dict] = None,
        preprocessor_config: Optional[Dict] = None
    ):
        """
        Initialize feature pipeline.
        
        Args:
            extractor_config: Configuration for feature extractor
            preprocessor_config: Configuration for preprocessor
        """
        from src.features.extractor import BGCFeatureExtractor
        
        extractor_config = extractor_config or {}
        preprocessor_config = preprocessor_config or {}
        
        self.extractor = BGCFeatureExtractor(**extractor_config)
        self.preprocessor = BGCPreprocessor(**preprocessor_config)
        
        self._is_fitted = False
        
        self.logger.info("Initialized feature pipeline")
    
    def fit(self, bgc_data: List[Dict]) -> "FeaturePipeline":
        """
        Fit the complete pipeline.
        
        Args:
            bgc_data: List of parsed BGC dictionaries
            
        Returns:
            Self
        """
        # Extract features
        features_df = self.extractor.fit_transform(bgc_data)
        
        # Get feature columns (exclude metadata)
        feature_cols = [
            col for col in features_df.columns
            if col not in ["bgc_id", "is_antibiotic"]
        ]
        
        # Fit preprocessor
        self.preprocessor.feature_columns = feature_cols
        self.preprocessor.fit(features_df[feature_cols])
        
        self._is_fitted = True
        
        return self
    
    def transform(self, bgc_data: List[Dict]) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Transform BGC data to preprocessed features.
        
        Args:
            bgc_data: List of parsed BGC dictionaries
            
        Returns:
            Tuple of (features, labels)
        """
        if not self._is_fitted:
            raise RuntimeError("Pipeline must be fitted before transform")
        
        # Extract features
        features_df = self.extractor.transform(bgc_data)
        
        # Separate metadata
        bgc_ids = features_df["bgc_id"]
        labels = features_df["is_antibiotic"].astype(int)
        
        # Preprocess features
        feature_cols = [
            col for col in features_df.columns
            if col not in ["bgc_id", "is_antibiotic"]
        ]
        X = self.preprocessor.transform(features_df[feature_cols])
        
        return X, labels
    
    def fit_transform(
        self,
        bgc_data: List[Dict]
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Fit and transform in one step.
        
        Args:
            bgc_data: List of parsed BGC dictionaries
            
        Returns:
            Tuple of (features, labels)
        """
        self.fit(bgc_data)
        return self.transform(bgc_data)
    
    def save(self, output_dir: Union[str, Path]) -> Dict[str, Path]:
        """
        Save pipeline components.
        
        Args:
            output_dir: Output directory
            
        Returns:
            Dictionary of saved paths
        """
        output_dir = Path(output_dir)
        ensure_dir(output_dir)
        
        paths = {
            "extractor": self.extractor.save(output_dir / "feature_config.json"),
            "preprocessor": self.preprocessor.save(output_dir / "preprocessor.pkl")
        }
        
        self.logger.info(f"Saved feature pipeline to {output_dir}")
        
        return paths
    
    @classmethod
    def load(cls, model_dir: Union[str, Path]) -> "FeaturePipeline":
        """
        Load pipeline from saved components.
        
        Args:
            model_dir: Directory containing saved components
            
        Returns:
            Loaded pipeline
        """
        from src.features.extractor import BGCFeatureExtractor
        
        model_dir = Path(model_dir)
        
        pipeline = cls.__new__(cls)
        pipeline.extractor = BGCFeatureExtractor.load(
            model_dir / "feature_config.json"
        )
        pipeline.preprocessor = BGCPreprocessor.load(
            model_dir / "preprocessor.pkl"
        )
        pipeline._is_fitted = True
        
        logger.info(f"Loaded feature pipeline from {model_dir}")
        
        return pipeline


def preprocess_features(
    X: pd.DataFrame,
    normalization: str = "standard",
    handle_missing: str = "median",
    remove_low_variance: bool = True
) -> pd.DataFrame:
    """
    Convenience function to preprocess features.
    
    Args:
        X: Feature matrix
        normalization: Scaling method
        handle_missing: Missing value strategy
        remove_low_variance: Whether to remove low variance features
        
    Returns:
        Preprocessed feature matrix
    """
    preprocessor = BGCPreprocessor(
        normalization=normalization,
        handle_missing=handle_missing,
        remove_low_variance=remove_low_variance
    )
    
    return preprocessor.fit_transform(X)
