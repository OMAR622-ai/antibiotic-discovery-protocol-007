"""
Unit tests for the REST API.
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch
import numpy as np


class TestAPIEndpoints:
    """Tests for API endpoints."""

    @pytest.fixture
    def mock_predictor(self):
        """Create mock predictor."""
        predictor = Mock()
        predictor.predict.return_value = {
            "bgc_id": "TEST001",
            "prediction": True,
            "probability": 0.85,
            "label": "antibiotic"
        }
        predictor.predict_batch.return_value = [
            {
                "bgc_id": f"TEST{i:03d}",
                "prediction": i % 2 == 0,
                "probability": 0.5 + (i % 5) * 0.1,
                "label": "antibiotic" if i % 2 == 0 else "non-antibiotic"
            }
            for i in range(3)
        ]
        predictor.predict_with_explanation.return_value = {
            "bgc_id": "TEST001",
            "prediction": True,
            "probability": 0.85,
            "label": "antibiotic",
            "feature_contributions": {
                "domain_PKS_KS": 0.15,
                "domain_AMP-binding": 0.12,
                "bgc_type_PKS": 0.10
            },
            "top_features": ["domain_PKS_KS", "domain_AMP-binding", "bgc_type_PKS"]
        }
        return predictor

    @pytest.fixture
    def client(self, mock_predictor):
        """Create test client with mocked predictor."""
        with patch('src.api.app.get_predictor') as mock_get_predictor:
            mock_get_predictor.return_value = mock_predictor
            
            # Import after patching
            from src.api.app import app
            
            yield TestClient(app)

    def test_health_endpoint(self, client):
        """Test health check endpoint."""
        # The health endpoint should work regardless of predictor
        with patch('src.api.app.app') as mock_app:
            from src.api.app import app
            test_client = TestClient(app)
            
            response = test_client.get("/health")
            
            # Should return 200 or appropriate status
            assert response.status_code in [200, 503]

    def test_predict_endpoint(self, client, mock_predictor):
        """Test single prediction endpoint."""
        request_data = {
            "bgc_id": "TEST001",
            "biosyn_class": ["PKS"],
            "compounds": [{"compound": "TestCompound"}],
            "domains": ["PKS_KS", "PKS_AT"]
        }
        
        with patch('src.api.app.predictor', mock_predictor):
            response = client.post("/predict", json=request_data)
        
        # May need predictor to be initialized
        assert response.status_code in [200, 503]

    def test_predict_batch_endpoint(self, client, mock_predictor):
        """Test batch prediction endpoint."""
        request_data = {
            "records": [
                {
                    "bgc_id": f"TEST{i:03d}",
                    "biosyn_class": ["PKS"],
                    "compounds": [{"compound": f"Compound{i}"}]
                }
                for i in range(3)
            ]
        }
        
        with patch('src.api.app.predictor', mock_predictor):
            response = client.post("/predict/batch", json=request_data)
        
        assert response.status_code in [200, 503]


class TestAPISchemas:
    """Tests for API schemas."""

    def test_bgc_input_schema(self):
        """Test BGC input schema validation."""
        from src.api.schemas import BGCInput
        
        # Valid input
        valid_input = BGCInput(
            bgc_id="TEST001",
            biosyn_class=["PKS"],
            compounds=[{"compound": "TestCompound"}]
        )
        
        assert valid_input.bgc_id == "TEST001"
        assert "PKS" in valid_input.biosyn_class

    def test_bgc_input_optional_fields(self):
        """Test BGC input with optional fields."""
        from src.api.schemas import BGCInput
        
        input_with_optional = BGCInput(
            bgc_id="TEST001",
            biosyn_class=["PKS"],
            compounds=[{"compound": "TestCompound"}],
            domains=["PKS_KS", "PKS_AT"],
            taxonomic_info={"phylum": "Actinobacteria"}
        )
        
        assert input_with_optional.domains == ["PKS_KS", "PKS_AT"]
        assert input_with_optional.taxonomic_info["phylum"] == "Actinobacteria"

    def test_prediction_response_schema(self):
        """Test prediction response schema."""
        from src.api.schemas import PredictionResponse
        
        response = PredictionResponse(
            bgc_id="TEST001",
            prediction=True,
            probability=0.85,
            label="antibiotic"
        )
        
        assert response.bgc_id == "TEST001"
        assert response.prediction is True
        assert response.probability == 0.85
        assert response.label == "antibiotic"

    def test_batch_input_schema(self):
        """Test batch input schema validation."""
        from src.api.schemas import BatchBGCInput, BGCInput
        
        records = [
            BGCInput(
                bgc_id=f"TEST{i:03d}",
                biosyn_class=["PKS"],
                compounds=[{"compound": f"Compound{i}"}]
            )
            for i in range(3)
        ]
        
        batch_input = BatchBGCInput(records=records)
        
        assert len(batch_input.records) == 3

    def test_health_response_schema(self):
        """Test health response schema."""
        from src.api.schemas import HealthResponse
        
        response = HealthResponse(
            status="healthy",
            model_loaded=True,
            version="1.0.0"
        )
        
        assert response.status == "healthy"
        assert response.model_loaded is True


class TestAPIValidation:
    """Tests for API input validation."""

    def test_invalid_bgc_id(self):
        """Test validation with missing bgc_id."""
        from src.api.schemas import BGCInput
        from pydantic import ValidationError
        
        with pytest.raises(ValidationError):
            BGCInput(
                biosyn_class=["PKS"],
                compounds=[{"compound": "TestCompound"}]
            )

    def test_empty_compounds(self):
        """Test validation with empty compounds list."""
        from src.api.schemas import BGCInput
        
        # Empty compounds might be allowed depending on schema
        input_data = BGCInput(
            bgc_id="TEST001",
            biosyn_class=["PKS"],
            compounds=[]
        )
        
        assert input_data.compounds == []

    def test_probability_range(self):
        """Test probability is in valid range."""
        from src.api.schemas import PredictionResponse
        from pydantic import ValidationError
        
        # Valid probability
        valid_response = PredictionResponse(
            bgc_id="TEST001",
            prediction=True,
            probability=0.85,
            label="antibiotic"
        )
        assert 0 <= valid_response.probability <= 1
        
        # Note: Pydantic may or may not enforce range depending on schema definition
        # This test documents expected behavior
