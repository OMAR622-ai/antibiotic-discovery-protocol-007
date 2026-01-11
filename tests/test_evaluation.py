"""
Unit tests for evaluation metrics module.
"""

import numpy as np
import pytest
from pathlib import Path
import tempfile

from src.evaluation.metrics import ModelEvaluator


class TestModelEvaluator:
    """Tests for the model evaluator."""

    @pytest.fixture
    def evaluator(self, tmp_path):
        """Create evaluator instance."""
        config = {
            "evaluation": {
                "metrics": [
                    "accuracy",
                    "precision",
                    "recall",
                    "f1",
                    "auc_roc",
                    "auc_pr"
                ],
                "threshold": 0.5,
                "bootstrap_ci": False
            }
        }
        return ModelEvaluator(config, output_dir=tmp_path)

    @pytest.fixture
    def sample_predictions(self):
        """Generate sample predictions."""
        np.random.seed(42)
        n_samples = 100
        
        # True labels - balanced classes
        y_true = np.array([0] * 50 + [1] * 50)
        
        # Predictions - slightly correlated with true labels
        y_pred = y_true.copy()
        # Add some noise
        noise_idx = np.random.choice(n_samples, size=15, replace=False)
        y_pred[noise_idx] = 1 - y_pred[noise_idx]
        
        # Probabilities - correlated with predictions
        y_proba = np.zeros((n_samples, 2))
        for i in range(n_samples):
            if y_true[i] == 1:
                y_proba[i, 1] = np.random.uniform(0.5, 0.95)
            else:
                y_proba[i, 1] = np.random.uniform(0.05, 0.5)
            y_proba[i, 0] = 1 - y_proba[i, 1]
        
        return y_true, y_pred, y_proba

    def test_evaluator_init(self, evaluator):
        """Test evaluator initialization."""
        assert evaluator is not None
        assert "accuracy" in evaluator.metrics

    def test_compute_basic_metrics(self, evaluator, sample_predictions):
        """Test computing basic metrics."""
        y_true, y_pred, y_proba = sample_predictions
        
        metrics = evaluator.evaluate(y_true, y_pred, y_proba)
        
        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1" in metrics
        
        # Check value ranges
        for metric_name in ["accuracy", "precision", "recall", "f1"]:
            assert 0 <= metrics[metric_name] <= 1

    def test_compute_auc_metrics(self, evaluator, sample_predictions):
        """Test computing AUC metrics."""
        y_true, y_pred, y_proba = sample_predictions
        
        metrics = evaluator.evaluate(y_true, y_pred, y_proba)
        
        assert "auc_roc" in metrics
        assert "auc_pr" in metrics
        
        # AUC should be reasonable for correlated predictions
        assert metrics["auc_roc"] > 0.5
        assert metrics["auc_pr"] > 0.5

    def test_confusion_matrix(self, evaluator, sample_predictions):
        """Test confusion matrix computation."""
        y_true, y_pred, _ = sample_predictions
        
        cm = evaluator.compute_confusion_matrix(y_true, y_pred)
        
        assert cm.shape == (2, 2)
        assert cm.sum() == len(y_true)

    def test_classification_report(self, evaluator, sample_predictions):
        """Test classification report generation."""
        y_true, y_pred, _ = sample_predictions
        
        report = evaluator.get_classification_report(y_true, y_pred)
        
        assert isinstance(report, dict)
        assert "0" in report or 0 in report  # Class labels
        assert "1" in report or 1 in report

    def test_threshold_optimization(self, evaluator, sample_predictions):
        """Test finding optimal threshold."""
        y_true, _, y_proba = sample_predictions
        
        optimal_threshold = evaluator.find_optimal_threshold(
            y_true, 
            y_proba[:, 1],
            metric="f1"
        )
        
        assert 0 < optimal_threshold < 1

    def test_evaluate_with_custom_threshold(self, evaluator, sample_predictions):
        """Test evaluation with custom threshold."""
        y_true, y_pred, y_proba = sample_predictions
        
        # Evaluate with different thresholds
        metrics_05 = evaluator.evaluate(y_true, y_pred, y_proba, threshold=0.5)
        metrics_03 = evaluator.evaluate(y_true, y_pred, y_proba, threshold=0.3)
        
        # Different thresholds should potentially give different metrics
        # (depending on probability distribution)
        assert isinstance(metrics_05, dict)
        assert isinstance(metrics_03, dict)

    def test_save_metrics(self, evaluator, sample_predictions, tmp_path):
        """Test saving metrics to file."""
        y_true, y_pred, y_proba = sample_predictions
        
        metrics = evaluator.evaluate(y_true, y_pred, y_proba)
        
        # Save metrics
        save_path = tmp_path / "metrics.json"
        evaluator.save_metrics(metrics, save_path)
        
        assert save_path.exists()
        
        # Load and verify
        import json
        with open(save_path) as f:
            loaded_metrics = json.load(f)
        
        assert "accuracy" in loaded_metrics


class TestMetricComputation:
    """Tests for individual metric computations."""

    def test_accuracy(self):
        """Test accuracy computation."""
        y_true = np.array([0, 0, 1, 1, 1])
        y_pred = np.array([0, 0, 1, 1, 0])
        
        accuracy = (y_true == y_pred).mean()
        
        assert accuracy == 0.8

    def test_precision_recall_f1(self):
        """Test precision, recall, F1 computation."""
        y_true = np.array([0, 0, 1, 1, 1, 1])
        y_pred = np.array([0, 1, 1, 1, 0, 1])
        
        # Manual computation
        tp = np.sum((y_true == 1) & (y_pred == 1))  # 3
        fp = np.sum((y_true == 0) & (y_pred == 1))  # 1
        fn = np.sum((y_true == 1) & (y_pred == 0))  # 1
        
        precision = tp / (tp + fp)  # 3/4 = 0.75
        recall = tp / (tp + fn)  # 3/4 = 0.75
        f1 = 2 * precision * recall / (precision + recall)  # 0.75
        
        assert precision == 0.75
        assert recall == 0.75
        assert f1 == 0.75

    def test_perfect_predictions(self):
        """Test metrics for perfect predictions."""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        assert accuracy_score(y_true, y_pred) == 1.0
        assert precision_score(y_true, y_pred) == 1.0
        assert recall_score(y_true, y_pred) == 1.0
        assert f1_score(y_true, y_pred) == 1.0

    def test_all_wrong_predictions(self):
        """Test metrics for all wrong predictions."""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([1, 1, 0, 0])
        
        from sklearn.metrics import accuracy_score, precision_score
        
        assert accuracy_score(y_true, y_pred) == 0.0
        assert precision_score(y_true, y_pred) == 0.0

    def test_auc_roc_computation(self):
        """Test AUC-ROC computation."""
        y_true = np.array([0, 0, 1, 1])
        y_scores = np.array([0.1, 0.4, 0.35, 0.8])
        
        from sklearn.metrics import roc_auc_score
        
        auc = roc_auc_score(y_true, y_scores)
        
        assert 0 <= auc <= 1
        # This example should have AUC > 0.5 (better than random)
        assert auc > 0.5


class TestPlotGeneration:
    """Tests for plot generation (mocked or skipped if matplotlib unavailable)."""

    @pytest.fixture
    def evaluator_with_plots(self, tmp_path):
        """Create evaluator with plotting enabled."""
        config = {
            "evaluation": {
                "metrics": ["accuracy", "auc_roc"],
                "generate_plots": True
            }
        }
        return ModelEvaluator(config, output_dir=tmp_path)

    def test_plot_roc_curve(self, evaluator_with_plots, tmp_path):
        """Test ROC curve plotting."""
        np.random.seed(42)
        
        y_true = np.array([0] * 50 + [1] * 50)
        y_scores = np.where(
            y_true == 1,
            np.random.uniform(0.5, 0.9, len(y_true)),
            np.random.uniform(0.1, 0.5, len(y_true))
        )
        
        try:
            evaluator_with_plots.plot_roc_curve(
                y_true, 
                y_scores,
                save_path=tmp_path / "roc.png"
            )
            
            assert (tmp_path / "roc.png").exists()
        except ImportError:
            pytest.skip("matplotlib not available")

    def test_plot_precision_recall_curve(self, evaluator_with_plots, tmp_path):
        """Test precision-recall curve plotting."""
        np.random.seed(42)
        
        y_true = np.array([0] * 50 + [1] * 50)
        y_scores = np.where(
            y_true == 1,
            np.random.uniform(0.5, 0.9, len(y_true)),
            np.random.uniform(0.1, 0.5, len(y_true))
        )
        
        try:
            evaluator_with_plots.plot_precision_recall_curve(
                y_true,
                y_scores,
                save_path=tmp_path / "pr.png"
            )
            
            assert (tmp_path / "pr.png").exists()
        except ImportError:
            pytest.skip("matplotlib not available")

    def test_plot_confusion_matrix(self, evaluator_with_plots, tmp_path):
        """Test confusion matrix plotting."""
        y_true = np.array([0] * 40 + [1] * 60)
        y_pred = y_true.copy()
        y_pred[:10] = 1 - y_pred[:10]  # Add some errors
        
        try:
            evaluator_with_plots.plot_confusion_matrix(
                y_true,
                y_pred,
                save_path=tmp_path / "cm.png"
            )
            
            assert (tmp_path / "cm.png").exists()
        except ImportError:
            pytest.skip("matplotlib not available")
