"""
Prediction Service Module

Handles model predictions for new BGC data.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.models.classifier import BaseClassifier, AntibioticRandomForest
from src.features.extractor import BGCFeatureExtractor
from src.features.preprocessor import BGCPreprocessor, FeaturePipeline
from src.utils.logger import get_logger, LoggerMixin
from src.utils.helpers import ensure_dir

logger = get_logger(__name__)


class AntibioticPredictor(LoggerMixin):
    """
    Prediction service for antibiotic classification.
    
    Provides predictions with probability scores and interpretability.
    """
    
    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        feature_config_path: Optional[Union[str, Path]] = None,
        preprocessor_path: Optional[Union[str, Path]] = None,
        threshold: float = 0.5
    ):
        """
        Initialize predictor.
        
        Args:
            model_path: Path to saved model
            feature_config_path: Path to feature extractor config
            preprocessor_path: Path to preprocessor
            threshold: Classification threshold
        """
        self.model_path = model_path
        self.feature_config_path = feature_config_path
        self.preprocessor_path = preprocessor_path
        self.threshold = threshold
        
        self.model = None
        self.feature_extractor = None
        self.preprocessor = None
        
        self._is_loaded = False
        
        if model_path:
            self.load()
    
    def load(
        self,
        model_path: Optional[Union[str, Path]] = None,
        feature_config_path: Optional[Union[str, Path]] = None,
        preprocessor_path: Optional[Union[str, Path]] = None
    ) -> "AntibioticPredictor":
        """
        Load model and preprocessing components.
        
        Args:
            model_path: Path to saved model
            feature_config_path: Path to feature extractor config
            preprocessor_path: Path to preprocessor
            
        Returns:
            Self
        """
        model_path = Path(model_path or self.model_path)
        
        # Load model
        self.model = AntibioticRandomForest.load(model_path)
        self.logger.info(f"Loaded model from {model_path}")
        
        # Determine paths for feature config and preprocessor
        model_dir = model_path.parent
        
        if feature_config_path is None:
            feature_config_path = model_dir / "feature_config.json"
        
        if preprocessor_path is None:
            preprocessor_path = model_dir / "preprocessor.pkl"
        
        # Load feature extractor if available
        if Path(feature_config_path).exists():
            self.feature_extractor = BGCFeatureExtractor.load(feature_config_path)
            self.logger.info(f"Loaded feature extractor from {feature_config_path}")
        
        # Load preprocessor if available
        if Path(preprocessor_path).exists():
            self.preprocessor = BGCPreprocessor.load(preprocessor_path)
            self.logger.info(f"Loaded preprocessor from {preprocessor_path}")
        
        self._is_loaded = True
        
        return self
    
    def predict(
        self,
        bgc_data: Union[Dict, List[Dict], pd.DataFrame],
        return_proba: bool = True,
        return_features: bool = False
    ) -> Dict[str, Any]:
        """
        Make predictions on BGC data.
        
        Args:
            bgc_data: BGC data (dict, list of dicts, or DataFrame)
            return_proba: Whether to return probabilities
            return_features: Whether to return extracted features
            
        Returns:
            Prediction results dictionary
        """
        if not self._is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")
        
        # Handle different input types
        if isinstance(bgc_data, dict):
            bgc_data = [bgc_data]
        
        # Extract features if needed
        if isinstance(bgc_data, list):
            if self.feature_extractor is None:
                raise RuntimeError("Feature extractor not loaded")
            
            features_df = self.feature_extractor.transform(bgc_data)
            bgc_ids = features_df["bgc_id"].tolist()
            
            # Get feature columns
            feature_cols = [
                col for col in features_df.columns
                if col not in ["bgc_id", "is_antibiotic"]
            ]
            X = features_df[feature_cols]
        else:
            # Assume DataFrame with features
            X = bgc_data
            bgc_ids = X.index.tolist() if not X.index.is_integer() else list(range(len(X)))
        
        # Preprocess if available
        if self.preprocessor is not None:
            X = self.preprocessor.transform(X)
        
        # Make predictions
        y_pred = self.model.predict(X)
        
        # Get probabilities
        y_proba = None
        if return_proba:
            y_proba = self.model.predict_proba(X)
        
        # Build results
        results = {
            "predictions": [],
            "summary": {
                "total": len(y_pred),
                "antibiotic": int(sum(y_pred)),
                "non_antibiotic": int(len(y_pred) - sum(y_pred))
            }
        }
        
        for i, (bgc_id, pred) in enumerate(zip(bgc_ids, y_pred)):
            pred_result = {
                "bgc_id": bgc_id,
                "prediction": int(pred),
                "label": "Antibiotic" if pred == 1 else "Non-antibiotic"
            }
            
            if y_proba is not None:
                pred_result["probability_antibiotic"] = float(y_proba[i, 1])
                pred_result["probability_non_antibiotic"] = float(y_proba[i, 0])
                pred_result["confidence"] = float(max(y_proba[i]))
            
            results["predictions"].append(pred_result)
        
        if return_features:
            results["features"] = X.to_dict(orient="records")
        
        return results
    
    def predict_single(
        self,
        bgc_data: Dict,
        explain: bool = False
    ) -> Dict[str, Any]:
        """
        Make prediction on a single BGC.
        
        Args:
            bgc_data: Single BGC data dictionary
            explain: Whether to include feature contributions
            
        Returns:
            Prediction result
        """
        result = self.predict([bgc_data], return_proba=True, return_features=explain)
        
        prediction = result["predictions"][0]
        
        if explain and "features" in result:
            # Get feature importance for this prediction
            features = result["features"][0]
            importances = self.model.get_feature_importance()
            
            # Calculate feature contributions
            contributions = []
            for _, row in importances.head(10).iterrows():
                feature = row["feature"]
                if feature in features:
                    contributions.append({
                        "feature": feature,
                        "value": features[feature],
                        "importance": row["importance"]
                    })
            
            prediction["feature_contributions"] = contributions
        
        return prediction
    
    def predict_batch(
        self,
        bgc_data_list: List[Dict],
        batch_size: int = 100
    ) -> Dict[str, Any]:
        """
        Make predictions on multiple BGCs in batches.
        
        Args:
            bgc_data_list: List of BGC data dictionaries
            batch_size: Batch size for processing
            
        Returns:
            Prediction results
        """
        all_predictions = []
        
        for i in range(0, len(bgc_data_list), batch_size):
            batch = bgc_data_list[i:i + batch_size]
            batch_results = self.predict(batch)
            all_predictions.extend(batch_results["predictions"])
        
        # Compute summary
        antibiotic_count = sum(1 for p in all_predictions if p["prediction"] == 1)
        
        return {
            "predictions": all_predictions,
            "summary": {
                "total": len(all_predictions),
                "antibiotic": antibiotic_count,
                "non_antibiotic": len(all_predictions) - antibiotic_count
            }
        }
    
    def predict_from_file(
        self,
        input_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None
    ) -> Dict[str, Any]:
        """
        Make predictions from file.
        
        Args:
            input_path: Path to input file (JSON or CSV)
            output_path: Path to save results
            
        Returns:
            Prediction results
        """
        input_path = Path(input_path)
        
        # Load data
        if input_path.suffix == ".json":
            with open(input_path, "r") as f:
                bgc_data = json.load(f)
            if isinstance(bgc_data, dict):
                bgc_data = [bgc_data]
        elif input_path.suffix == ".csv":
            df = pd.read_csv(input_path)
            results = self.predict(df)
        else:
            raise ValueError(f"Unsupported file format: {input_path.suffix}")
        
        if input_path.suffix == ".json":
            results = self.predict_batch(bgc_data)
        
        # Save results if requested
        if output_path:
            output_path = Path(output_path)
            ensure_dir(output_path.parent)
            
            with open(output_path, "w") as f:
                json.dump(results, f, indent=2)
            
            self.logger.info(f"Saved predictions to {output_path}")
        
        return results
    
    def get_threshold_analysis(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y_true: Union[np.ndarray, pd.Series],
        thresholds: Optional[List[float]] = None
    ) -> pd.DataFrame:
        """
        Analyze performance at different thresholds.
        
        Args:
            X: Feature matrix
            y_true: True labels
            thresholds: Thresholds to evaluate
            
        Returns:
            DataFrame with metrics at each threshold
        """
        from sklearn.metrics import precision_score, recall_score, f1_score
        
        if thresholds is None:
            thresholds = np.arange(0.1, 1.0, 0.1)
        
        if isinstance(y_true, pd.Series):
            y_true = y_true.values
        
        y_proba = self.model.predict_proba(X)[:, 1]
        
        results = []
        for thresh in thresholds:
            y_pred = (y_proba >= thresh).astype(int)
            
            results.append({
                "threshold": thresh,
                "precision": precision_score(y_true, y_pred, zero_division=0),
                "recall": recall_score(y_true, y_pred, zero_division=0),
                "f1": f1_score(y_true, y_pred, zero_division=0),
                "n_positive": int(sum(y_pred)),
                "n_negative": int(len(y_pred) - sum(y_pred))
            })
        
        return pd.DataFrame(results)
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model.
        
        Returns:
            Model information dictionary
        """
        if not self._is_loaded:
            return {"loaded": False}
        
        info = {
            "loaded": True,
            "model_type": type(self.model).__name__,
            "model_params": self.model.get_params() if hasattr(self.model, "get_params") else {},
            "threshold": self.threshold,
            "has_feature_extractor": self.feature_extractor is not None,
            "has_preprocessor": self.preprocessor is not None
        }
        
        if self.model._feature_names:
            info["n_features"] = len(self.model._feature_names)
            info["feature_names"] = self.model._feature_names[:10]  # First 10
        
        return info


def load_predictor(
    model_dir: Union[str, Path],
    model_name: str = "best_model"
) -> AntibioticPredictor:
    """
    Convenience function to load a predictor.
    
    Args:
        model_dir: Directory containing model files
        model_name: Name of the model file
        
    Returns:
        Loaded predictor
    """
    model_dir = Path(model_dir)
    
    predictor = AntibioticPredictor(
        model_path=model_dir / f"{model_name}.pkl",
        feature_config_path=model_dir / "feature_config.json",
        preprocessor_path=model_dir / "preprocessor.pkl"
    )
    
    return predictor
