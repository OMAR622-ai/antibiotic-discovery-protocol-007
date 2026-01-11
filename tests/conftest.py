"""
Pytest configuration and fixtures for the test suite.
"""

import os
import sys
import pytest
import tempfile
import numpy as np
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


@pytest.fixture(scope="session")
def test_data_dir():
    """Provide a temporary directory for test data."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture(scope="session")
def sample_config():
    """Provide sample configuration for tests."""
    return {
        "data": {
            "mibig_version": "3.1",
            "raw_dir": "data/raw",
            "processed_dir": "data/processed"
        },
        "features": {
            "bgc_types": True,
            "domain_counts": True,
            "structural_features": True,
            "taxonomic_features": True,
            "gene_features": False,
            "max_domains": 100
        },
        "preprocessing": {
            "scaler": "standard",
            "handle_missing": "median",
            "handle_outliers": False,
            "feature_selection": None,
            "n_features": 50
        },
        "model": {
            "type": "random_forest",
            "n_estimators": 50,
            "max_depth": 10,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
            "class_weight": "balanced",
            "random_state": 42,
            "n_jobs": 1
        },
        "training": {
            "cv_folds": 3,
            "test_size": 0.2,
            "val_size": 0.1,
            "random_state": 42,
            "early_stopping": False,
            "hyperparameter_tuning": {
                "enabled": False
            }
        },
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


@pytest.fixture
def sample_bgc_record():
    """Provide a sample BGC record for testing."""
    return {
        "bgc_id": "BGC0000001",
        "biosyn_class": ["PKS", "NRPS"],
        "compounds": [
            {
                "compound": "TestAntibiotic",
                "chem_acts": ["Antibacterial"],
                "molecular_formula": "C20H25NO3"
            }
        ],
        "domains": [
            "PKS_KS", "PKS_AT", "PKS_DH", "PKS_KR",
            "AMP-binding", "Condensation", "PP-binding"
        ],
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
            {"gene_name": "pksA", "gene_kind": "biosynthetic"},
            {"gene_name": "pksB", "gene_kind": "biosynthetic"},
            {"gene_name": "regR", "gene_kind": "regulatory"}
        ],
        "cluster_length": 50000,
        "is_antibiotic": True
    }


@pytest.fixture
def sample_bgc_records(sample_bgc_record):
    """Provide multiple sample BGC records for batch testing."""
    records = []
    for i in range(20):
        record = sample_bgc_record.copy()
        record["bgc_id"] = f"BGC{i:07d}"
        record["is_antibiotic"] = i % 3 == 0  # 7 antibiotics out of 20
        
        # Vary the biosyn_class
        if i % 4 == 0:
            record["biosyn_class"] = ["PKS"]
        elif i % 4 == 1:
            record["biosyn_class"] = ["NRPS"]
        elif i % 4 == 2:
            record["biosyn_class"] = ["PKS", "NRPS"]
        else:
            record["biosyn_class"] = ["Terpene"]
        
        records.append(record)
    
    return records


@pytest.fixture
def sample_training_data():
    """Provide sample training data (features and labels)."""
    np.random.seed(42)
    n_samples = 200
    n_features = 30
    
    # Generate features
    X = np.random.randn(n_samples, n_features)
    
    # Generate labels with some correlation to features
    logits = X[:, 0] + 0.5 * X[:, 1] - 0.3 * X[:, 2] + np.random.randn(n_samples) * 0.5
    y = (logits > 0).astype(int)
    
    return X, y


@pytest.fixture
def feature_names():
    """Provide sample feature names."""
    names = []
    
    # BGC type features
    for bgc_type in ["PKS", "NRPS", "Terpene", "RiPP", "Other"]:
        names.append(f"bgc_type_{bgc_type}")
    
    # Domain count features
    for domain in ["PKS_KS", "PKS_AT", "AMP-binding", "Condensation"]:
        names.append(f"domain_{domain}")
    
    # Structural features
    names.extend([
        "n_compounds", "n_domains", "n_unique_domains",
        "cluster_length", "n_genes", "n_biosynthetic_genes"
    ])
    
    # Taxonomic features
    for level in ["phylum", "class", "order", "family", "genus"]:
        names.append(f"tax_{level}_encoded")
    
    return names


@pytest.fixture(autouse=True)
def set_random_seed():
    """Set random seed for reproducibility."""
    np.random.seed(42)


@pytest.fixture
def tmp_model_dir(tmp_path):
    """Provide temporary directory for model outputs."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    return model_dir


@pytest.fixture
def mock_trained_model(tmp_model_dir, sample_training_data):
    """Provide a mock trained model for testing."""
    from src.models.classifier import AntibioticRandomForest
    
    X, y = sample_training_data
    
    config = {
        "model": {
            "type": "random_forest",
            "n_estimators": 10,
            "max_depth": 5,
            "random_state": 42,
            "n_jobs": 1
        }
    }
    
    model = AntibioticRandomForest(config)
    model.fit(X, y)
    
    model_path = tmp_model_dir / "test_model.pkl"
    model.save(model_path)
    
    return model, model_path
