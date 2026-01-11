"""
Evaluation Metrics Module

Comprehensive evaluation metrics for antibiotic classification.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
    matthews_corrcoef,
    balanced_accuracy_score,
    cohen_kappa_score
)
from sklearn.calibration import calibration_curve

from src.utils.logger import get_logger, LoggerMixin
from src.utils.helpers import ensure_dir

logger = get_logger(__name__)


class ModelEvaluator(LoggerMixin):
    """
    Comprehensive model evaluation for antibiotic classification.
    
    Computes various metrics and generates evaluation plots.
    """
    
    def __init__(
        self,
        threshold: float = 0.5,
        optimize_threshold: bool = False,
        optimization_metric: str = "f1",
        output_dir: Optional[Union[str, Path]] = None
    ):
        """
        Initialize evaluator.
        
        Args:
            threshold: Classification threshold
            optimize_threshold: Whether to optimize threshold
            optimization_metric: Metric to optimize (f1, precision, recall)
            output_dir: Directory to save evaluation results
        """
        self.threshold = threshold
        self.optimize_threshold = optimize_threshold
        self.optimization_metric = optimization_metric
        self.output_dir = Path(output_dir) if output_dir else None
        
        self._results = {}
        
        if self.output_dir:
            ensure_dir(self.output_dir)
        
        self.logger.info(f"Initialized evaluator with threshold={threshold}")
    
    def evaluate(
        self,
        y_true: Union[np.ndarray, pd.Series],
        y_pred: Optional[Union[np.ndarray, pd.Series]] = None,
        y_proba: Optional[Union[np.ndarray, pd.Series]] = None,
        model: Optional[Any] = None,
        X: Optional[Union[np.ndarray, pd.DataFrame]] = None
    ) -> Dict[str, Any]:
        """
        Evaluate model predictions.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels (optional if y_proba provided)
            y_proba: Predicted probabilities
            model: Model for predictions (optional)
            X: Features for model prediction (optional)
            
        Returns:
            Dictionary with evaluation metrics
        """
        # Convert to numpy
        if isinstance(y_true, pd.Series):
            y_true = y_true.values
        
        # Get predictions from model if needed
        if y_pred is None and y_proba is None:
            if model is None or X is None:
                raise ValueError("Provide y_pred/y_proba or model with X")
            
            y_pred = model.predict(X)
            y_proba = model.predict_proba(X)[:, 1]
        
        # Get predictions from probabilities
        if y_pred is None and y_proba is not None:
            if self.optimize_threshold:
                self.threshold = self._optimize_threshold(y_true, y_proba)
            y_pred = (y_proba >= self.threshold).astype(int)
        
        if isinstance(y_pred, pd.Series):
            y_pred = y_pred.values
        if isinstance(y_proba, pd.Series):
            y_proba = y_proba.values
        
        # Compute metrics
        self._results = {
            "threshold": self.threshold,
            "n_samples": len(y_true),
            "n_positive": int(sum(y_true)),
            "n_negative": int(len(y_true) - sum(y_true))
        }
        
        # Basic metrics
        self._results["accuracy"] = accuracy_score(y_true, y_pred)
        self._results["balanced_accuracy"] = balanced_accuracy_score(y_true, y_pred)
        self._results["precision"] = precision_score(y_true, y_pred, zero_division=0)
        self._results["recall"] = recall_score(y_true, y_pred, zero_division=0)
        self._results["f1_score"] = f1_score(y_true, y_pred, zero_division=0)
        
        # Specificity
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        self._results["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else 0
        self._results["sensitivity"] = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        # Additional metrics
        self._results["matthews_corrcoef"] = matthews_corrcoef(y_true, y_pred)
        self._results["cohen_kappa"] = cohen_kappa_score(y_true, y_pred)
        
        # Confusion matrix
        self._results["confusion_matrix"] = {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)
        }
        
        # Probability-based metrics
        if y_proba is not None:
            self._results["roc_auc"] = roc_auc_score(y_true, y_proba)
            self._results["pr_auc"] = average_precision_score(y_true, y_proba)
            
            # Store curves for plotting
            fpr, tpr, _ = roc_curve(y_true, y_proba)
            precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_proba)
            
            self._results["roc_curve"] = {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist()
            }
            self._results["pr_curve"] = {
                "precision": precision_curve.tolist(),
                "recall": recall_curve.tolist()
            }
        
        self.logger.info(
            f"Evaluation complete: Accuracy={self._results['accuracy']:.4f}, "
            f"F1={self._results['f1_score']:.4f}, "
            f"ROC-AUC={self._results.get('roc_auc', 'N/A')}"
        )
        
        return self._results
    
    def _optimize_threshold(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray
    ) -> float:
        """
        Find optimal classification threshold.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            
        Returns:
            Optimal threshold
        """
        thresholds = np.arange(0.1, 0.9, 0.05)
        best_score = 0
        best_threshold = 0.5
        
        for thresh in thresholds:
            y_pred = (y_proba >= thresh).astype(int)
            
            if self.optimization_metric == "f1":
                score = f1_score(y_true, y_pred, zero_division=0)
            elif self.optimization_metric == "precision":
                score = precision_score(y_true, y_pred, zero_division=0)
            elif self.optimization_metric == "recall":
                score = recall_score(y_true, y_pred, zero_division=0)
            else:
                score = f1_score(y_true, y_pred, zero_division=0)
            
            if score > best_score:
                best_score = score
                best_threshold = thresh
        
        self.logger.info(
            f"Optimized threshold: {best_threshold:.2f} "
            f"(best {self.optimization_metric}: {best_score:.4f})"
        )
        
        return best_threshold
    
    def get_classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        target_names: Optional[List[str]] = None
    ) -> str:
        """
        Get detailed classification report.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            target_names: Class names
            
        Returns:
            Classification report string
        """
        if target_names is None:
            target_names = ["Non-antibiotic", "Antibiotic"]
        
        return classification_report(y_true, y_pred, target_names=target_names)
    
    def analyze_calibration(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        n_bins: int = 10
    ) -> Dict[str, Any]:
        """
        Analyze probability calibration.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            n_bins: Number of calibration bins
            
        Returns:
            Calibration analysis results
        """
        fraction_pos, mean_predicted = calibration_curve(
            y_true, y_proba, n_bins=n_bins
        )
        
        # Compute Expected Calibration Error (ECE)
        bin_counts, _ = np.histogram(y_proba, bins=n_bins, range=(0, 1))
        ece = np.sum(
            np.abs(fraction_pos - mean_predicted) * bin_counts[:len(fraction_pos)]
        ) / len(y_true)
        
        return {
            "fraction_positive": fraction_pos.tolist(),
            "mean_predicted": mean_predicted.tolist(),
            "expected_calibration_error": float(ece)
        }
    
    def compare_train_test(
        self,
        train_metrics: Dict[str, float],
        test_metrics: Dict[str, float]
    ) -> Dict[str, Any]:
        """
        Compare training and test metrics for overfitting analysis.
        
        Args:
            train_metrics: Training set metrics
            test_metrics: Test set metrics
            
        Returns:
            Comparison results
        """
        comparison = {}
        
        for metric in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
            if metric in train_metrics and metric in test_metrics:
                train_val = train_metrics[metric]
                test_val = test_metrics[metric]
                diff = train_val - test_val
                
                comparison[metric] = {
                    "train": train_val,
                    "test": test_val,
                    "difference": diff,
                    "overfit_warning": diff > 0.1  # >10% drop is concerning
                }
        
        # Overall overfitting assessment
        avg_diff = np.mean([
            v["difference"] for v in comparison.values()
        ])
        comparison["overfitting_score"] = avg_diff
        comparison["is_overfitting"] = avg_diff > 0.1
        
        return comparison
    
    def plot_results(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        save_path: Optional[Union[str, Path]] = None
    ) -> None:
        """
        Generate evaluation plots.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities
            save_path: Directory to save plots
        """
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
        except ImportError:
            self.logger.warning("matplotlib/seaborn not available for plotting")
            return
        
        save_path = Path(save_path) if save_path else self.output_dir
        if save_path:
            ensure_dir(save_path)
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Non-antibiotic", "Antibiotic"],
            yticklabels=["Non-antibiotic", "Antibiotic"],
            ax=axes[0, 0]
        )
        axes[0, 0].set_title("Confusion Matrix")
        axes[0, 0].set_ylabel("True Label")
        axes[0, 0].set_xlabel("Predicted Label")
        
        if y_proba is not None:
            # ROC Curve
            fpr, tpr, _ = roc_curve(y_true, y_proba)
            roc_auc = roc_auc_score(y_true, y_proba)
            
            axes[0, 1].plot(fpr, tpr, color="darkorange", lw=2,
                          label=f"ROC (AUC = {roc_auc:.3f})")
            axes[0, 1].plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
            axes[0, 1].set_xlim([0.0, 1.0])
            axes[0, 1].set_ylim([0.0, 1.05])
            axes[0, 1].set_xlabel("False Positive Rate")
            axes[0, 1].set_ylabel("True Positive Rate")
            axes[0, 1].set_title("ROC Curve")
            axes[0, 1].legend(loc="lower right")
            
            # Precision-Recall Curve
            precision, recall, _ = precision_recall_curve(y_true, y_proba)
            pr_auc = average_precision_score(y_true, y_proba)
            
            axes[1, 0].plot(recall, precision, color="darkorange", lw=2,
                          label=f"PR (AUC = {pr_auc:.3f})")
            axes[1, 0].set_xlim([0.0, 1.0])
            axes[1, 0].set_ylim([0.0, 1.05])
            axes[1, 0].set_xlabel("Recall")
            axes[1, 0].set_ylabel("Precision")
            axes[1, 0].set_title("Precision-Recall Curve")
            axes[1, 0].legend(loc="lower left")
            
            # Probability Distribution
            axes[1, 1].hist(y_proba[y_true == 0], bins=30, alpha=0.5,
                          label="Non-antibiotic", density=True)
            axes[1, 1].hist(y_proba[y_true == 1], bins=30, alpha=0.5,
                          label="Antibiotic", density=True)
            axes[1, 1].axvline(x=self.threshold, color="red", linestyle="--",
                              label=f"Threshold ({self.threshold})")
            axes[1, 1].set_xlabel("Predicted Probability")
            axes[1, 1].set_ylabel("Density")
            axes[1, 1].set_title("Probability Distribution")
            axes[1, 1].legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path / "evaluation_plots.png", dpi=300, bbox_inches="tight")
            plt.savefig(save_path / "evaluation_plots.pdf", bbox_inches="tight")
            self.logger.info(f"Saved evaluation plots to {save_path}")
        
        plt.close()
    
    def plot_feature_importance(
        self,
        importance_df: pd.DataFrame,
        top_n: int = 20,
        save_path: Optional[Union[str, Path]] = None
    ) -> None:
        """
        Plot feature importance.
        
        Args:
            importance_df: DataFrame with feature importances
            top_n: Number of top features to show
            save_path: Path to save plot
        """
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
        except ImportError:
            self.logger.warning("matplotlib/seaborn not available for plotting")
            return
        
        top_features = importance_df.head(top_n)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        sns.barplot(
            data=top_features,
            y="feature",
            x="importance",
            palette="viridis",
            ax=ax
        )
        
        # Add error bars
        ax.errorbar(
            top_features["importance"],
            range(len(top_features)),
            xerr=top_features["std"],
            fmt="none",
            color="black",
            capsize=3
        )
        
        ax.set_xlabel("Importance")
        ax.set_ylabel("Feature")
        ax.set_title(f"Top {top_n} Feature Importances")
        
        plt.tight_layout()
        
        save_path = Path(save_path) if save_path else self.output_dir
        if save_path:
            ensure_dir(save_path)
            plt.savefig(save_path / "feature_importance.png", dpi=300, bbox_inches="tight")
            self.logger.info(f"Saved feature importance plot to {save_path}")
        
        plt.close()
    
    def save_results(
        self,
        output_path: Optional[Union[str, Path]] = None
    ) -> Path:
        """
        Save evaluation results to file.
        
        Args:
            output_path: Output file path
            
        Returns:
            Path to saved file
        """
        if not self._results:
            raise RuntimeError("No results to save. Run evaluate() first.")
        
        if output_path is None:
            output_path = self.output_dir / "evaluation_results.json"
        else:
            output_path = Path(output_path)
        
        ensure_dir(output_path.parent)
        
        # Convert numpy arrays to lists for JSON serialization
        results_json = {}
        for key, value in self._results.items():
            if isinstance(value, np.ndarray):
                results_json[key] = value.tolist()
            elif isinstance(value, (np.floating, np.integer)):
                results_json[key] = float(value)
            else:
                results_json[key] = value
        
        with open(output_path, "w") as f:
            json.dump(results_json, f, indent=2)
        
        self.logger.info(f"Saved evaluation results to {output_path}")
        
        return output_path
    
    def get_summary(self) -> Dict[str, float]:
        """
        Get summary of key metrics.
        
        Returns:
            Dictionary with key metrics
        """
        if not self._results:
            return {}
        
        return {
            "accuracy": self._results.get("accuracy", 0),
            "precision": self._results.get("precision", 0),
            "recall": self._results.get("recall", 0),
            "f1_score": self._results.get("f1_score", 0),
            "roc_auc": self._results.get("roc_auc", 0),
            "pr_auc": self._results.get("pr_auc", 0),
            "mcc": self._results.get("matthews_corrcoef", 0)
        }


def evaluate_model(
    model,
    X_test: Union[np.ndarray, pd.DataFrame],
    y_test: Union[np.ndarray, pd.Series],
    output_dir: Optional[str] = None,
    plot: bool = True
) -> Dict[str, Any]:
    """
    Convenience function to evaluate a model.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        output_dir: Directory to save results
        plot: Whether to generate plots
        
    Returns:
        Evaluation results
    """
    evaluator = ModelEvaluator(
        optimize_threshold=True,
        output_dir=output_dir
    )
    
    # Get predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # Evaluate
    results = evaluator.evaluate(y_test, y_pred=y_pred, y_proba=y_proba)
    
    # Generate plots
    if plot and output_dir:
        if isinstance(y_test, pd.Series):
            y_test = y_test.values
        evaluator.plot_results(y_test, y_pred, y_proba)
        
        # Feature importance
        if hasattr(model, "get_feature_importance"):
            importance_df = model.get_feature_importance()
            evaluator.plot_feature_importance(importance_df)
    
    # Save results
    if output_dir:
        evaluator.save_results()
    
    return results
