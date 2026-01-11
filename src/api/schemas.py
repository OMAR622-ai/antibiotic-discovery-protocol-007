"""
API Schemas

Pydantic models for API request/response validation.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field, validator


# ============================================================================
# Request Schemas
# ============================================================================

class DomainCounts(BaseModel):
    """Protein domain counts for a BGC."""
    
    class Config:
        extra = "allow"  # Allow any domain names


class BGCInput(BaseModel):
    """Input schema for a single BGC prediction."""
    
    bgc_id: Optional[str] = Field(None, description="BGC identifier")
    bgc_type: str = Field(..., description="BGC type (e.g., NRPS, PKS)")
    domain_counts: Optional[Dict[str, int]] = Field(
        None, description="Protein domain counts"
    )
    organism: Optional[str] = Field(None, description="Source organism name")
    bgc_length: Optional[int] = Field(None, description="BGC length in base pairs")
    gene_count: Optional[int] = Field(None, description="Number of genes")
    
    class Config:
        schema_extra = {
            "example": {
                "bgc_id": "BGC0001234",
                "bgc_type": "NRPS",
                "domain_counts": {
                    "AMP-binding": 5,
                    "Condensation": 4,
                    "PP-binding": 5
                },
                "organism": "Streptomyces coelicolor",
                "bgc_length": 45000,
                "gene_count": 15
            }
        }


class BatchBGCInput(BaseModel):
    """Input schema for batch BGC prediction."""
    
    bgcs: List[BGCInput] = Field(..., description="List of BGCs to predict")
    
    @validator("bgcs")
    def validate_batch_size(cls, v):
        if len(v) > 1000:
            raise ValueError("Maximum batch size is 1000")
        return v


class FeatureInput(BaseModel):
    """Input schema for prediction with pre-extracted features."""
    
    features: Dict[str, float] = Field(..., description="Feature dictionary")
    
    class Config:
        schema_extra = {
            "example": {
                "features": {
                    "bgc_type_NRPS": 1.0,
                    "bgc_type_PKS": 0.0,
                    "domain_AMP-binding": 5,
                    "bgc_length": 45000,
                    "gene_count": 15
                }
            }
        }


# ============================================================================
# Response Schemas
# ============================================================================

class PredictionResult(BaseModel):
    """Single prediction result."""
    
    bgc_id: Optional[str] = Field(None, description="BGC identifier")
    prediction: int = Field(..., description="Predicted class (0 or 1)")
    label: str = Field(..., description="Prediction label")
    probability_antibiotic: float = Field(
        ..., ge=0, le=1, description="Probability of antibiotic class"
    )
    probability_non_antibiotic: float = Field(
        ..., ge=0, le=1, description="Probability of non-antibiotic class"
    )
    confidence: float = Field(
        ..., ge=0, le=1, description="Prediction confidence"
    )


class PredictionSummary(BaseModel):
    """Summary of batch predictions."""
    
    total: int = Field(..., description="Total number of predictions")
    antibiotic: int = Field(..., description="Number predicted as antibiotic")
    non_antibiotic: int = Field(..., description="Number predicted as non-antibiotic")


class PredictionResponse(BaseModel):
    """Response for prediction requests."""
    
    predictions: List[PredictionResult] = Field(..., description="Prediction results")
    summary: PredictionSummary = Field(..., description="Prediction summary")
    processing_time_ms: Optional[float] = Field(
        None, description="Processing time in milliseconds"
    )


class FeatureContribution(BaseModel):
    """Feature contribution to prediction."""
    
    feature: str = Field(..., description="Feature name")
    value: float = Field(..., description="Feature value")
    importance: float = Field(..., description="Feature importance")


class ExplainedPrediction(PredictionResult):
    """Prediction with feature explanations."""
    
    feature_contributions: Optional[List[FeatureContribution]] = Field(
        None, description="Top feature contributions"
    )


# ============================================================================
# Model Info Schemas
# ============================================================================

class ModelInfo(BaseModel):
    """Model information."""
    
    model_type: str = Field(..., description="Type of model")
    n_features: int = Field(..., description="Number of input features")
    threshold: float = Field(..., description="Classification threshold")
    model_params: Dict[str, Any] = Field(..., description="Model parameters")
    loaded: bool = Field(..., description="Whether model is loaded")


class HealthResponse(BaseModel):
    """Health check response."""
    
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    timestamp: datetime = Field(default_factory=datetime.now)
    version: str = Field(..., description="API version")


# ============================================================================
# Error Schemas
# ============================================================================

class ErrorResponse(BaseModel):
    """Error response."""
    
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Error details")


class ValidationError(BaseModel):
    """Validation error response."""
    
    loc: List[str] = Field(..., description="Error location")
    msg: str = Field(..., description="Error message")
    type: str = Field(..., description="Error type")
