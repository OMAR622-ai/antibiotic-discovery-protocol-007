"""
Unit tests for feature extraction and preprocessing modules.
"""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import Mock, patch

from src.features.extractor import BGCFeatureExtractor
from src.features.preprocessor import BGCPreprocessor, FeaturePipeline


class TestBGCFeatureExtractor:
    """Tests for the BGC feature extractor."""

    @pytest.fixture
    def extractor(self):
        """Create feature extractor instance."""
        config = {
            "features": {
                "bgc_types": True,
                "domain_counts": True,
                "structural_features": True,
                "taxonomic_features": True,
                "gene_features": False,
                "max_domains": 100
            }
        }
        return BGCFeatureExtractor(config)

    @pytest.fixture
    def sample_bgc(self):
        """Create sample BGC record."""
        return {
            "bgc_id": "BGC0000001",
            "biosyn_class": ["PKS", "NRPS"],
            "compounds": [
                {
                    "compound": "TestCompound",
                    "molecular_formula": "C20H25NO3",
                    "chem_acts": ["Antibacterial"]
                }
            ],
            "domains": ["PKS_KS", "PKS_AT", "AMP-binding", "PKS_KS"],
            "taxonomic_info": {
                "kingdom": "Bacteria",
                "phylum": "Actinobacteria",
                "class": "Actinomycetes",
                "order": "Streptomycetales",
                "family": "Streptomycetaceae",
                "genus": "Streptomyces",
                "species": "coelicolor"
            },
            "genes": [
                {"gene_name": "gene1", "gene_kind": "biosynthetic"},
                {"gene_name": "gene2", "gene_kind": "regulatory"},
                {"gene_name": "gene3", "gene_kind": "biosynthetic"}
            ],
            "cluster_length": 50000,
            "is_antibiotic": True
        }

    def test_extract_bgc_type_features(self, extractor, sample_bgc):
        """Test BGC type feature extraction."""
        features = extractor._extract_bgc_type_features(sample_bgc)
        
        assert isinstance(features, dict)
        assert "bgc_type_PKS" in features or "bgc_type_Polyketide" in features
        
        # At least one type should be present
        pks_values = [v for k, v in features.items() if "pks" in k.lower() or "polyketide" in k.lower()]
        assert any(v == 1 for v in pks_values)

    def test_extract_domain_features(self, extractor, sample_bgc):
        """Test domain count feature extraction."""
        features = extractor._extract_domain_features(sample_bgc)
        
        assert isinstance(features, dict)
        assert "n_domains" in features
        assert features["n_domains"] == 4
        assert "n_unique_domains" in features
        assert features["n_unique_domains"] == 3  # PKS_KS, PKS_AT, AMP-binding

    def test_extract_structural_features(self, extractor, sample_bgc):
        """Test structural feature extraction."""
        features = extractor._extract_structural_features(sample_bgc)
        
        assert isinstance(features, dict)
        
        # Check cluster length features
        if "cluster_length" in features:
            assert features["cluster_length"] == 50000
        
        # Check compound count
        assert "n_compounds" in features
        assert features["n_compounds"] == 1

    def test_extract_taxonomic_features(self, extractor, sample_bgc):
        """Test taxonomic feature extraction."""
        features = extractor._extract_taxonomic_features(sample_bgc)
        
        assert isinstance(features, dict)
        
        # Should have encoded taxonomic levels
        tax_features = [k for k in features.keys() if "tax_" in k]
        assert len(tax_features) > 0

    def test_extract_features_single(self, extractor, sample_bgc):
        """Test extracting all features from single record."""
        features = extractor.extract_features(sample_bgc)
        
        assert isinstance(features, dict)
        assert "bgc_id" in features
        assert features["bgc_id"] == "BGC0000001"

    def test_extract_features_batch(self, extractor, sample_bgc):
        """Test batch feature extraction."""
        records = [sample_bgc.copy() for _ in range(5)]
        for i, rec in enumerate(records):
            rec["bgc_id"] = f"BGC{i:07d}"
        
        df = extractor.extract_features_batch(records)
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 5
        assert "bgc_id" in df.columns


class TestBGCPreprocessor:
    """Tests for the BGC preprocessor."""

    @pytest.fixture
    def preprocessor(self):
        """Create preprocessor instance."""
        config = {
            "preprocessing": {
                "scaler": "standard",
                "handle_missing": "median",
                "handle_outliers": False,
                "feature_selection": None,
                "n_features": 50
            }
        }
        return BGCPreprocessor(config)

    @pytest.fixture
    def sample_features_df(self):
        """Create sample features DataFrame."""
        np.random.seed(42)
        n_samples = 100
        
        return pd.DataFrame({
            "bgc_id": [f"BGC{i:07d}" for i in range(n_samples)],
            "feature_1": np.random.randn(n_samples),
            "feature_2": np.random.randn(n_samples) * 10 + 5,
            "feature_3": np.random.randint(0, 100, n_samples).astype(float),
            "feature_4": np.random.choice([0, 1], n_samples).astype(float),
            "feature_with_nan": np.where(
                np.random.rand(n_samples) > 0.9,
                np.nan,
                np.random.randn(n_samples)
            )
        })

    def test_fit(self, preprocessor, sample_features_df):
        """Test fitting preprocessor."""
        X = sample_features_df.drop(columns=["bgc_id"])
        
        preprocessor.fit(X)
        
        assert preprocessor.fitted
        assert preprocessor.scaler is not None

    def test_transform(self, preprocessor, sample_features_df):
        """Test transforming features."""
        X = sample_features_df.drop(columns=["bgc_id"])
        
        preprocessor.fit(X)
        X_transformed = preprocessor.transform(X)
        
        assert isinstance(X_transformed, np.ndarray)
        assert X_transformed.shape[0] == len(X)
        
        # Check scaling (mean ~0, std ~1 for standard scaler)
        means = np.nanmean(X_transformed, axis=0)
        stds = np.nanstd(X_transformed, axis=0)
        
        assert np.allclose(means, 0, atol=0.1)
        assert np.allclose(stds, 1, atol=0.1)

    def test_fit_transform(self, preprocessor, sample_features_df):
        """Test fit_transform."""
        X = sample_features_df.drop(columns=["bgc_id"])
        
        X_transformed = preprocessor.fit_transform(X)
        
        assert preprocessor.fitted
        assert isinstance(X_transformed, np.ndarray)

    def test_handle_missing_values(self, preprocessor, sample_features_df):
        """Test handling of missing values."""
        X = sample_features_df.drop(columns=["bgc_id"])
        
        # Ensure there are NaN values
        assert X.isna().any().any()
        
        X_transformed = preprocessor.fit_transform(X)
        
        # After transformation, should have no NaN
        assert not np.isnan(X_transformed).any()

    def test_different_scalers(self, sample_features_df):
        """Test different scaler types."""
        X = sample_features_df.drop(columns=["bgc_id"])
        
        for scaler_type in ["standard", "minmax", "robust"]:
            config = {
                "preprocessing": {
                    "scaler": scaler_type,
                    "handle_missing": "median"
                }
            }
            preprocessor = BGCPreprocessor(config)
            X_transformed = preprocessor.fit_transform(X)
            
            assert X_transformed.shape == (len(X), len(X.columns))


class TestFeaturePipeline:
    """Tests for the feature pipeline."""

    @pytest.fixture
    def pipeline_config(self):
        """Create pipeline configuration."""
        return {
            "features": {
                "bgc_types": True,
                "domain_counts": True,
                "structural_features": True,
                "taxonomic_features": False,
                "max_domains": 50
            },
            "preprocessing": {
                "scaler": "standard",
                "handle_missing": "median",
                "handle_outliers": False
            }
        }

    @pytest.fixture
    def sample_records(self):
        """Create sample BGC records."""
        return [
            {
                "bgc_id": f"BGC{i:07d}",
                "biosyn_class": ["PKS"] if i % 2 == 0 else ["NRPS"],
                "compounds": [{"compound": f"Compound{i}"}],
                "domains": ["PKS_KS", "PKS_AT"] if i % 2 == 0 else ["AMP-binding"],
                "is_antibiotic": i % 3 == 0
            }
            for i in range(50)
        ]

    def test_pipeline_fit_transform(self, pipeline_config, sample_records):
        """Test pipeline fit_transform."""
        pipeline = FeaturePipeline(pipeline_config)
        
        X, y = pipeline.fit_transform(sample_records)
        
        assert isinstance(X, np.ndarray)
        assert isinstance(y, np.ndarray)
        assert len(X) == len(sample_records)
        assert len(y) == len(sample_records)

    def test_pipeline_transform(self, pipeline_config, sample_records):
        """Test pipeline transform after fitting."""
        pipeline = FeaturePipeline(pipeline_config)
        
        # Split records
        train_records = sample_records[:40]
        test_records = sample_records[40:]
        
        # Fit on train
        X_train, y_train = pipeline.fit_transform(train_records)
        
        # Transform test
        X_test, y_test = pipeline.transform(test_records)
        
        assert X_test.shape[1] == X_train.shape[1]  # Same number of features
        assert len(X_test) == len(test_records)

    def test_pipeline_save_load(self, pipeline_config, sample_records, tmp_path):
        """Test saving and loading pipeline."""
        pipeline = FeaturePipeline(pipeline_config)
        pipeline.fit_transform(sample_records)
        
        # Save
        save_path = tmp_path / "pipeline.pkl"
        pipeline.save(save_path)
        
        assert save_path.exists()
        
        # Load
        loaded_pipeline = FeaturePipeline.load(save_path)
        
        # Transform with loaded pipeline
        X_loaded, y_loaded = loaded_pipeline.transform(sample_records[:5])
        
        assert len(X_loaded) == 5

    def test_pipeline_get_feature_names(self, pipeline_config, sample_records):
        """Test getting feature names from pipeline."""
        pipeline = FeaturePipeline(pipeline_config)
        pipeline.fit_transform(sample_records)
        
        feature_names = pipeline.get_feature_names()
        
        assert isinstance(feature_names, list)
        assert len(feature_names) > 0
