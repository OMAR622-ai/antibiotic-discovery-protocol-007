"""
Unit tests for ML model modules.
"""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from unittest.mock import Mock, patch
import tempfile

from src.models.classifier import (
    AntibioticRandomForest,
    AntibioticGradientBoosting,
    create_classifier
)
from src.models.trainer import ModelTrainer
from src.models.predictor import AntibioticPredictor


class TestClassifiers:
    """Tests for classifier classes."""

    @pytest.fixture
    def sample_data(self):
        """Generate sample training data."""
        np.random.seed(42)
        n_samples = 200
        n_features = 20
        
        X = np.random.randn(n_samples, n_features)
        # Create separable classes
        y = (X[:, 0] + X[:, 1] > 0).astype(int)
        
        return X, y

    @pytest.fixture
    def rf_config(self):
        """Random Forest configuration."""
        return {
            "model": {
                "type": "random_forest",
                "n_estimators": 50,
                "max_depth": 10,
                "min_samples_split": 5,
                "min_samples_leaf": 2,
                "class_weight": "balanced",
                "random_state": 42,
                "n_jobs": 1
            }
        }

    @pytest.fixture
    def gb_config(self):
        """Gradient Boosting configuration."""
        return {
            "model": {
                "type": "gradient_boosting",
                "n_estimators": 50,
                "max_depth": 5,
                "learning_rate": 0.1,
                "random_state": 42
            }
        }

    def test_random_forest_init(self, rf_config):
        """Test Random Forest initialization."""
        model = AntibioticRandomForest(rf_config)
        
        assert model.model is not None
        assert model.model.n_estimators == 50

    def test_random_forest_fit_predict(self, rf_config, sample_data):
        """Test Random Forest training and prediction."""
        X, y = sample_data
        model = AntibioticRandomForest(rf_config)
        
        # Train
        model.fit(X, y)
        
        # Predict
        predictions = model.predict(X)
        
        assert len(predictions) == len(y)
        assert set(predictions).issubset({0, 1})

    def test_random_forest_predict_proba(self, rf_config, sample_data):
        """Test Random Forest probability prediction."""
        X, y = sample_data
        model = AntibioticRandomForest(rf_config)
        model.fit(X, y)
        
        probas = model.predict_proba(X)
        
        assert probas.shape == (len(X), 2)
        assert np.allclose(probas.sum(axis=1), 1.0)
        assert np.all(probas >= 0) and np.all(probas <= 1)

    def test_gradient_boosting_init(self, gb_config):
        """Test Gradient Boosting initialization."""
        model = AntibioticGradientBoosting(gb_config)
        
        assert model.model is not None

    def test_gradient_boosting_fit_predict(self, gb_config, sample_data):
        """Test Gradient Boosting training and prediction."""
        X, y = sample_data
        model = AntibioticGradientBoosting(gb_config)
        
        model.fit(X, y)
        predictions = model.predict(X)
        
        assert len(predictions) == len(y)

    def test_create_classifier_factory(self, rf_config, gb_config):
        """Test classifier factory function."""
        rf_model = create_classifier(rf_config)
        assert isinstance(rf_model, AntibioticRandomForest)
        
        gb_model = create_classifier(gb_config)
        assert isinstance(gb_model, AntibioticGradientBoosting)

    def test_feature_importance(self, rf_config, sample_data):
        """Test feature importance extraction."""
        X, y = sample_data
        model = AntibioticRandomForest(rf_config)
        model.fit(X, y)
        
        importance = model.get_feature_importance()
        
        assert len(importance) == X.shape[1]
        assert all(i >= 0 for i in importance)

    def test_model_save_load(self, rf_config, sample_data, tmp_path):
        """Test model saving and loading."""
        X, y = sample_data
        model = AntibioticRandomForest(rf_config)
        model.fit(X, y)
        
        # Save
        save_path = tmp_path / "model.pkl"
        model.save(save_path)
        
        assert save_path.exists()
        
        # Load
        loaded_model = AntibioticRandomForest.load(save_path)
        
        # Compare predictions
        orig_preds = model.predict(X[:10])
        loaded_preds = loaded_model.predict(X[:10])
        
        np.testing.assert_array_equal(orig_preds, loaded_preds)


class TestModelTrainer:
    """Tests for the model trainer."""

    @pytest.fixture
    def trainer_config(self):
        """Trainer configuration."""
        return {
            "model": {
                "type": "random_forest",
                "n_estimators": 20,
                "max_depth": 5,
                "random_state": 42,
                "n_jobs": 1
            },
            "training": {
                "cv_folds": 3,
                "test_size": 0.2,
                "random_state": 42,
                "early_stopping": False,
                "hyperparameter_tuning": {
                    "enabled": False
                }
            }
        }

    @pytest.fixture
    def sample_data(self):
        """Generate sample training data."""
        np.random.seed(42)
        n_samples = 150
        n_features = 15
        
        X = np.random.randn(n_samples, n_features)
        y = (X[:, 0] + X[:, 1] + np.random.randn(n_samples) * 0.5 > 0).astype(int)
        
        return X, y

    def test_trainer_init(self, trainer_config, tmp_path):
        """Test trainer initialization."""
        trainer = ModelTrainer(trainer_config, output_dir=tmp_path)
        
        assert trainer.config == trainer_config
        assert trainer.output_dir == tmp_path

    def test_train_basic(self, trainer_config, sample_data, tmp_path):
        """Test basic training."""
        X, y = sample_data
        trainer = ModelTrainer(trainer_config, output_dir=tmp_path)
        
        results = trainer.train(X, y)
        
        assert "model" in results
        assert "metrics" in results
        assert results["model"] is not None

    def test_cross_validation(self, trainer_config, sample_data, tmp_path):
        """Test cross-validation."""
        X, y = sample_data
        trainer = ModelTrainer(trainer_config, output_dir=tmp_path)
        
        cv_results = trainer.cross_validate(X, y, n_folds=3)
        
        assert "fold_scores" in cv_results
        assert "mean_accuracy" in cv_results
        assert len(cv_results["fold_scores"]) == 3

    def test_train_with_validation_split(self, trainer_config, sample_data, tmp_path):
        """Test training with automatic validation split."""
        X, y = sample_data
        trainer = ModelTrainer(trainer_config, output_dir=tmp_path)
        
        results = trainer.train(X, y)
        
        # Should have training metrics
        assert "metrics" in results

    def test_save_results(self, trainer_config, sample_data, tmp_path):
        """Test saving training results."""
        X, y = sample_data
        trainer = ModelTrainer(trainer_config, output_dir=tmp_path)
        
        results = trainer.train(X, y)
        trainer.save_results(results)
        
        # Check that model file was saved
        model_files = list(tmp_path.glob("*.pkl"))
        assert len(model_files) > 0


class TestAntibioticPredictor:
    """Tests for the antibiotic predictor."""

    @pytest.fixture
    def trained_model_and_pipeline(self, tmp_path):
        """Create trained model and pipeline for testing."""
        np.random.seed(42)
        
        # Create and train a simple model
        X = np.random.randn(100, 10)
        y = (X[:, 0] > 0).astype(int)
        
        config = {
            "model": {
                "type": "random_forest",
                "n_estimators": 10,
                "max_depth": 3,
                "random_state": 42
            }
        }
        
        model = AntibioticRandomForest(config)
        model.fit(X, y)
        
        model_path = tmp_path / "model.pkl"
        model.save(model_path)
        
        # Create mock pipeline
        class MockPipeline:
            def __init__(self):
                self.feature_names = [f"feature_{i}" for i in range(10)]
            
            def transform(self, records):
                X = np.random.randn(len(records), 10)
                y = np.zeros(len(records))
                return X, y
            
            def get_feature_names(self):
                return self.feature_names
        
        pipeline = MockPipeline()
        pipeline_path = tmp_path / "pipeline.pkl"
        
        import pickle
        with open(pipeline_path, 'wb') as f:
            pickle.dump(pipeline, f)
        
        return model_path, pipeline_path

    def test_predictor_init(self, trained_model_and_pipeline):
        """Test predictor initialization."""
        model_path, pipeline_path = trained_model_and_pipeline
        
        predictor = AntibioticPredictor(
            model_path=model_path,
            pipeline_path=pipeline_path
        )
        
        assert predictor.model is not None
        assert predictor.pipeline is not None

    def test_predict_single(self, trained_model_and_pipeline):
        """Test predicting single record."""
        model_path, pipeline_path = trained_model_and_pipeline
        
        predictor = AntibioticPredictor(
            model_path=model_path,
            pipeline_path=pipeline_path
        )
        
        record = {
            "bgc_id": "TEST001",
            "biosyn_class": ["PKS"],
            "compounds": [{"compound": "TestCompound"}]
        }
        
        result = predictor.predict(record)
        
        assert "bgc_id" in result
        assert "prediction" in result
        assert "probability" in result
        assert result["prediction"] in [0, 1, True, False]
        assert 0 <= result["probability"] <= 1

    def test_predict_batch(self, trained_model_and_pipeline):
        """Test batch prediction."""
        model_path, pipeline_path = trained_model_and_pipeline
        
        predictor = AntibioticPredictor(
            model_path=model_path,
            pipeline_path=pipeline_path
        )
        
        records = [
            {
                "bgc_id": f"TEST{i:03d}",
                "biosyn_class": ["PKS"],
                "compounds": [{"compound": f"Compound{i}"}]
            }
            for i in range(5)
        ]
        
        results = predictor.predict_batch(records)
        
        assert len(results) == 5
        for result in results:
            assert "prediction" in result

    def test_predict_with_explanation(self, trained_model_and_pipeline):
        """Test prediction with feature explanation."""
        model_path, pipeline_path = trained_model_and_pipeline
        
        predictor = AntibioticPredictor(
            model_path=model_path,
            pipeline_path=pipeline_path
        )
        
        record = {
            "bgc_id": "TEST001",
            "biosyn_class": ["PKS"],
            "compounds": [{"compound": "TestCompound"}]
        }
        
        result = predictor.predict_with_explanation(record)
        
        assert "prediction" in result
        assert "probability" in result
        # Explanation may or may not be present depending on implementation


class TestEndToEndTraining:
    """Integration tests for end-to-end training."""

    def test_full_training_pipeline(self, tmp_path):
        """Test complete training pipeline."""
        np.random.seed(42)
        
        # Generate synthetic data
        n_samples = 100
        n_features = 20
        
        X = np.random.randn(n_samples, n_features)
        y = (X[:, 0] + X[:, 1] > 0).astype(int)
        
        # Split data
        split_idx = int(0.8 * n_samples)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Configure trainer
        config = {
            "model": {
                "type": "random_forest",
                "n_estimators": 20,
                "max_depth": 5,
                "random_state": 42,
                "n_jobs": 1
            },
            "training": {
                "cv_folds": 2,
                "random_state": 42
            }
        }
        
        # Train
        trainer = ModelTrainer(config, output_dir=tmp_path)
        results = trainer.train(X_train, y_train)
        
        # Validate
        model = results["model"]
        predictions = model.predict(X_test)
        accuracy = (predictions == y_test).mean()
        
        # Should achieve reasonable accuracy on this simple problem
        assert accuracy > 0.6
        
        # Save model
        model_path = tmp_path / "final_model.pkl"
        model.save(model_path)
        
        assert model_path.exists()
