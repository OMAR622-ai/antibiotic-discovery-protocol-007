"""
Model Training Pipeline

Handles model training, hyperparameter tuning, and cross-validation.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    cross_val_score,
    cross_validate,
    StratifiedKFold
)

from src.models.classifier import (
    AntibioticRandomForest,
    AntibioticGradientBoosting,
    BaseClassifier,
    create_model
)
from src.utils.logger import get_logger, LoggerMixin
from src.utils.helpers import ensure_dir, get_timestamp, Timer

logger = get_logger(__name__)


class ModelTrainer(LoggerMixin):
    """
    Training pipeline for antibiotic classification models.
    
    Handles:
    - Model training
    - Cross-validation
    - Hyperparameter tuning
    - Experiment tracking
    """
    
    def __init__(
        self,
        model_type: str = "random_forest",
        model_params: Optional[Dict] = None,
        cv_folds: int = 5,
        scoring: str = "roc_auc",
        random_state: int = 42,
        output_dir: Union[str, Path] = "data/models"
    ):
        """
        Initialize model trainer.
        
        Args:
            model_type: Type of classifier to train
            model_params: Model hyperparameters
            cv_folds: Number of cross-validation folds
            scoring: Scoring metric for evaluation
            random_state: Random seed
            output_dir: Directory to save models
        """
        self.model_type = model_type
        self.model_params = model_params or {}
        self.cv_folds = cv_folds
        self.scoring = scoring
        self.random_state = random_state
        self.output_dir = Path(output_dir)
        
        self.model = None
        self.cv_results = None
        self.training_history = []
        
        ensure_dir(self.output_dir)
        
        self.logger.info(
            f"Initialized trainer for {model_type} with {cv_folds}-fold CV"
        )
    
    def train(
        self,
        X_train: Union[np.ndarray, pd.DataFrame],
        y_train: Union[np.ndarray, pd.Series],
        X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_val: Optional[Union[np.ndarray, pd.Series]] = None,
        feature_names: Optional[List[str]] = None
    ) -> BaseClassifier:
        """
        Train the model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            feature_names: Feature names
            
        Returns:
            Trained model
        """
        self.logger.info(f"Training {self.model_type} on {X_train.shape[0]} samples")
        
        with Timer("Model training"):
            # Create model
            self.model = create_model(
                self.model_type,
                random_state=self.random_state,
                **self.model_params
            )
            
            # Get feature names
            if feature_names is None and isinstance(X_train, pd.DataFrame):
                feature_names = X_train.columns.tolist()
            
            # Train
            self.model.fit(X_train, y_train, feature_names=feature_names)
        
        # Evaluate on validation set if provided
        if X_val is not None and y_val is not None:
            val_score = self._evaluate(X_val, y_val)
            self.logger.info(f"Validation {self.scoring}: {val_score:.4f}")
        
        # Record training
        self.training_history.append({
            "timestamp": get_timestamp(),
            "n_samples": X_train.shape[0],
            "n_features": X_train.shape[1],
            "model_type": self.model_type,
            "model_params": self.model_params
        })
        
        return self.model
    
    def cross_validate(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        scoring: Optional[List[str]] = None
    ) -> Dict[str, np.ndarray]:
        """
        Perform cross-validation.
        
        Args:
            X: Feature matrix
            y: Labels
            scoring: Metrics to compute (default: multiple)
            
        Returns:
            Dictionary with CV results
        """
        self.logger.info(
            f"Running {self.cv_folds}-fold cross-validation"
        )
        
        if scoring is None:
            scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
        
        # Create model for CV
        model = create_model(
            self.model_type,
            random_state=self.random_state,
            **self.model_params
        )
        
        # Create CV splitter
        cv = StratifiedKFold(
            n_splits=self.cv_folds,
            shuffle=True,
            random_state=self.random_state
        )
        
        with Timer("Cross-validation"):
            # Convert to numpy if needed
            if isinstance(X, pd.DataFrame):
                X = X.values
            if isinstance(y, pd.Series):
                y = y.values
            
            # Run CV
            cv_results = cross_validate(
                model._model,  # Use sklearn model directly
                X, y,
                cv=cv,
                scoring=scoring,
                return_train_score=True,
                n_jobs=-1
            )
        
        # Process results
        self.cv_results = {}
        for metric in scoring:
            test_key = f"test_{metric}"
            train_key = f"train_{metric}"
            
            if test_key in cv_results:
                self.cv_results[f"{metric}_mean"] = cv_results[test_key].mean()
                self.cv_results[f"{metric}_std"] = cv_results[test_key].std()
                self.cv_results[f"{metric}_scores"] = cv_results[test_key].tolist()
            
            if train_key in cv_results:
                self.cv_results[f"{metric}_train_mean"] = cv_results[train_key].mean()
        
        # Log results
        for metric in scoring:
            mean = self.cv_results.get(f"{metric}_mean", 0)
            std = self.cv_results.get(f"{metric}_std", 0)
            self.logger.info(f"CV {metric}: {mean:.4f} (+/- {std:.4f})")
        
        return self.cv_results
    
    def tune_hyperparameters(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        param_grid: Optional[Dict] = None,
        method: str = "optuna",
        n_trials: int = 50,
        timeout: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Tune hyperparameters using various methods.
        
        Args:
            X: Feature matrix
            y: Labels
            param_grid: Parameter search space
            method: Tuning method (optuna, grid, random)
            n_trials: Number of trials for optuna/random
            timeout: Timeout in seconds
            
        Returns:
            Best parameters and scores
        """
        self.logger.info(f"Tuning hyperparameters using {method}")
        
        if param_grid is None:
            param_grid = self._get_default_param_grid()
        
        if method == "optuna":
            return self._tune_optuna(X, y, param_grid, n_trials, timeout)
        elif method == "grid":
            return self._tune_grid(X, y, param_grid)
        elif method == "random":
            return self._tune_random(X, y, param_grid, n_trials)
        else:
            raise ValueError(f"Unknown tuning method: {method}")
    
    def _tune_optuna(
        self,
        X: np.ndarray,
        y: np.ndarray,
        param_grid: Dict,
        n_trials: int,
        timeout: Optional[int]
    ) -> Dict[str, Any]:
        """Hyperparameter tuning with Optuna."""
        try:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
        except ImportError:
            self.logger.warning("Optuna not installed, falling back to random search")
            return self._tune_random(X, y, param_grid, n_trials)
        
        def objective(trial):
            params = {}
            
            # Sample parameters
            if "n_estimators" in param_grid:
                params["n_estimators"] = trial.suggest_categorical(
                    "n_estimators", param_grid["n_estimators"]
                )
            
            if "max_depth" in param_grid:
                depths = [d for d in param_grid["max_depth"] if d is not None]
                if depths:
                    params["max_depth"] = trial.suggest_categorical(
                        "max_depth", param_grid["max_depth"]
                    )
            
            if "min_samples_split" in param_grid:
                params["min_samples_split"] = trial.suggest_categorical(
                    "min_samples_split", param_grid["min_samples_split"]
                )
            
            if "min_samples_leaf" in param_grid:
                params["min_samples_leaf"] = trial.suggest_categorical(
                    "min_samples_leaf", param_grid["min_samples_leaf"]
                )
            
            if "max_features" in param_grid:
                params["max_features"] = trial.suggest_categorical(
                    "max_features", param_grid["max_features"]
                )
            
            # Create and evaluate model
            model = create_model(
                self.model_type,
                random_state=self.random_state,
                **params
            )
            
            cv = StratifiedKFold(
                n_splits=self.cv_folds,
                shuffle=True,
                random_state=self.random_state
            )
            
            if isinstance(X, pd.DataFrame):
                X_np = X.values
            else:
                X_np = X
            if isinstance(y, pd.Series):
                y_np = y.values
            else:
                y_np = y
            
            scores = cross_val_score(
                model._model, X_np, y_np,
                cv=cv,
                scoring=self.scoring,
                n_jobs=-1
            )
            
            return scores.mean()
        
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials, timeout=timeout)
        
        best_params = study.best_params
        best_score = study.best_value
        
        self.logger.info(f"Best {self.scoring}: {best_score:.4f}")
        self.logger.info(f"Best params: {best_params}")
        
        # Update model params
        self.model_params.update(best_params)
        
        return {
            "best_params": best_params,
            "best_score": best_score,
            "all_trials": [
                {"params": t.params, "score": t.value}
                for t in study.trials
            ]
        }
    
    def _tune_grid(
        self,
        X: np.ndarray,
        y: np.ndarray,
        param_grid: Dict
    ) -> Dict[str, Any]:
        """Grid search hyperparameter tuning."""
        from sklearn.model_selection import GridSearchCV
        
        model = create_model(
            self.model_type,
            random_state=self.random_state
        )
        
        grid_search = GridSearchCV(
            model._model,
            param_grid,
            scoring=self.scoring,
            cv=self.cv_folds,
            n_jobs=-1,
            verbose=1
        )
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        if isinstance(y, pd.Series):
            y = y.values
        
        grid_search.fit(X, y)
        
        self.model_params.update(grid_search.best_params_)
        
        return {
            "best_params": grid_search.best_params_,
            "best_score": grid_search.best_score_
        }
    
    def _tune_random(
        self,
        X: np.ndarray,
        y: np.ndarray,
        param_grid: Dict,
        n_trials: int
    ) -> Dict[str, Any]:
        """Random search hyperparameter tuning."""
        from sklearn.model_selection import RandomizedSearchCV
        
        model = create_model(
            self.model_type,
            random_state=self.random_state
        )
        
        random_search = RandomizedSearchCV(
            model._model,
            param_grid,
            n_iter=n_trials,
            scoring=self.scoring,
            cv=self.cv_folds,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=1
        )
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        if isinstance(y, pd.Series):
            y = y.values
        
        random_search.fit(X, y)
        
        self.model_params.update(random_search.best_params_)
        
        return {
            "best_params": random_search.best_params_,
            "best_score": random_search.best_score_
        }
    
    def _get_default_param_grid(self) -> Dict:
        """Get default parameter grid for model type."""
        if self.model_type == "random_forest":
            return {
                "n_estimators": [100, 200, 300, 500],
                "max_depth": [10, 15, 20, 30, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
                "max_features": ["sqrt", "log2", 0.3, 0.5]
            }
        elif self.model_type == "gradient_boosting":
            return {
                "n_estimators": [100, 200, 300],
                "learning_rate": [0.01, 0.05, 0.1, 0.2],
                "max_depth": [3, 5, 10, 15],
                "min_samples_split": [2, 5, 10],
                "subsample": [0.6, 0.8, 1.0]
            }
        else:
            return {}
    
    def _evaluate(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series]
    ) -> float:
        """Evaluate model on data."""
        from sklearn.metrics import (
            accuracy_score, roc_auc_score, f1_score
        )
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        if isinstance(y, pd.Series):
            y = y.values
        
        y_pred = self.model.predict(X)
        y_proba = self.model.predict_proba(X)[:, 1]
        
        metrics = {
            "accuracy": accuracy_score(y, y_pred),
            "f1": f1_score(y, y_pred),
            "roc_auc": roc_auc_score(y, y_proba)
        }
        
        return metrics.get(self.scoring, metrics["roc_auc"])
    
    def save_model(
        self,
        name: Optional[str] = None,
        include_metadata: bool = True
    ) -> Path:
        """
        Save trained model.
        
        Args:
            name: Model name (auto-generated if None)
            include_metadata: Whether to save metadata
            
        Returns:
            Path to saved model
        """
        if self.model is None:
            raise RuntimeError("No model to save")
        
        if name is None:
            name = f"{self.model_type}_{get_timestamp()}"
        
        model_path = self.output_dir / f"{name}.pkl"
        self.model.save(model_path)
        
        if include_metadata:
            metadata = {
                "model_type": self.model_type,
                "model_params": self.model_params,
                "cv_folds": self.cv_folds,
                "scoring": self.scoring,
                "cv_results": self.cv_results,
                "training_history": self.training_history,
                "timestamp": get_timestamp()
            }
            
            metadata_path = self.output_dir / f"{name}_metadata.json"
            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=2, default=str)
        
        self.logger.info(f"Saved model to {model_path}")
        
        return model_path
    
    def load_model(self, path: Union[str, Path]) -> BaseClassifier:
        """
        Load a saved model.
        
        Args:
            path: Path to saved model
            
        Returns:
            Loaded model
        """
        path = Path(path)
        
        if self.model_type == "random_forest":
            self.model = AntibioticRandomForest.load(path)
        elif self.model_type == "gradient_boosting":
            self.model = AntibioticGradientBoosting.load(path)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        return self.model


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[pd.Series] = None,
    model_type: str = "random_forest",
    tune_hyperparameters: bool = False,
    output_dir: str = "data/models",
    **model_params
) -> Tuple[BaseClassifier, Dict]:
    """
    Convenience function to train a model.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        model_type: Type of model
        tune_hyperparameters: Whether to tune hyperparameters
        output_dir: Directory to save model
        **model_params: Model parameters
        
    Returns:
        Tuple of (trained model, training results)
    """
    trainer = ModelTrainer(
        model_type=model_type,
        model_params=model_params,
        output_dir=output_dir
    )
    
    # Tune if requested
    if tune_hyperparameters:
        tune_results = trainer.tune_hyperparameters(X_train, y_train)
    
    # Train
    model = trainer.train(X_train, y_train, X_val, y_val)
    
    # Cross-validate
    cv_results = trainer.cross_validate(X_train, y_train)
    
    # Save
    model_path = trainer.save_model()
    
    results = {
        "cv_results": cv_results,
        "model_path": str(model_path)
    }
    
    if tune_hyperparameters:
        results["tune_results"] = tune_results
    
    return model, results
