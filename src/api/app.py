"""
FastAPI Application

REST API for antibiotic discovery predictions.
"""

import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Depends, Security, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security.api_key import APIKeyHeader
from pydantic import BaseSettings

from src.api.schemas import (
    BGCInput,
    BatchBGCInput,
    FeatureInput,
    PredictionResponse,
    PredictionResult,
    PredictionSummary,
    ExplainedPrediction,
    ModelInfo,
    HealthResponse,
    ErrorResponse
)
from src.models.predictor import AntibioticPredictor
from src.utils.logger import get_logger
from src.utils.helpers import load_config

logger = get_logger(__name__)


# ============================================================================
# Configuration
# ============================================================================

class Settings(BaseSettings):
    """API settings from environment variables."""
    
    app_name: str = "Antibiotic Discovery API"
    version: str = "1.0.0"
    debug: bool = False
    
    # Model settings
    model_path: str = "data/models/best_model.pkl"
    feature_config_path: str = "data/models/feature_config.json"
    preprocessor_path: str = "data/models/preprocessor.pkl"
    
    # API settings
    api_key: Optional[str] = None
    api_key_enabled: bool = False
    
    # CORS settings
    cors_origins: str = "*"
    
    class Config:
        env_prefix = "ANTIBIOTIC_"


settings = Settings()


# ============================================================================
# Application Setup
# ============================================================================

app = FastAPI(
    title=settings.app_name,
    description="""
    ## Antibiotic Discovery API
    
    Machine learning API for predicting antibiotic-producing potential 
    of Biosynthetic Gene Clusters (BGCs).
    
    ### Features
    - Single BGC prediction
    - Batch prediction
    - Feature importance explanations
    - Model information
    
    ### Authentication
    API key authentication can be enabled via environment variables.
    """,
    version=settings.version,
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins.split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Dependencies
# ============================================================================

# Global predictor instance
_predictor: Optional[AntibioticPredictor] = None

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_predictor() -> AntibioticPredictor:
    """Get or initialize the predictor."""
    global _predictor
    
    if _predictor is None:
        try:
            _predictor = AntibioticPredictor(
                model_path=settings.model_path,
                feature_config_path=settings.feature_config_path,
                preprocessor_path=settings.preprocessor_path
            )
            logger.info("Predictor initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize predictor: {e}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not available. Please check server logs."
            )
    
    return _predictor


async def verify_api_key(api_key: str = Security(API_KEY_HEADER)) -> bool:
    """Verify API key if authentication is enabled."""
    if not settings.api_key_enabled:
        return True
    
    if api_key is None or api_key != settings.api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key"
        )
    
    return True


# ============================================================================
# Event Handlers
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Initialize resources on startup."""
    logger.info(f"Starting {settings.app_name} v{settings.version}")
    
    # Pre-load model if available
    try:
        if Path(settings.model_path).exists():
            get_predictor()
            logger.info("Model pre-loaded successfully")
        else:
            logger.warning(f"Model not found at {settings.model_path}")
    except Exception as e:
        logger.warning(f"Could not pre-load model: {e}")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("Shutting down API")


# ============================================================================
# Endpoints
# ============================================================================

@app.get("/", include_in_schema=False)
async def root():
    """Root endpoint redirect to docs."""
    return {"message": "Welcome to Antibiotic Discovery API", "docs": "/docs"}


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"]
)
async def health_check():
    """
    Health check endpoint.
    
    Returns service status and model availability.
    """
    global _predictor
    
    return HealthResponse(
        status="healthy",
        model_loaded=_predictor is not None and _predictor._is_loaded,
        timestamp=datetime.now(),
        version=settings.version
    )


@app.get(
    "/model/info",
    response_model=ModelInfo,
    tags=["Model"],
    dependencies=[Depends(verify_api_key)]
)
async def get_model_info(predictor: AntibioticPredictor = Depends(get_predictor)):
    """
    Get model information.
    
    Returns details about the loaded model including type,
    number of features, and parameters.
    """
    info = predictor.get_model_info()
    
    return ModelInfo(
        model_type=info.get("model_type", "unknown"),
        n_features=info.get("n_features", 0),
        threshold=info.get("threshold", 0.5),
        model_params=info.get("model_params", {}),
        loaded=info.get("loaded", False)
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediction"],
    dependencies=[Depends(verify_api_key)]
)
async def predict_single(
    bgc: BGCInput,
    predictor: AntibioticPredictor = Depends(get_predictor)
):
    """
    Predict antibiotic potential for a single BGC.
    
    Provide BGC type and optional domain counts, organism,
    and structural information for prediction.
    """
    start_time = time.time()
    
    try:
        # Convert input to BGC data format
        bgc_data = {
            "bgc_id": bgc.bgc_id or "query",
            "bgc_types": [bgc.bgc_type],
            "domains": bgc.domain_counts or {},
            "organism": {"name": bgc.organism or "Unknown"},
            "locus_info": {"length": bgc.bgc_length or 0},
            "genes": [{"id": f"gene_{i}"} for i in range(bgc.gene_count or 0)],
            "compounds": []
        }
        
        result = predictor.predict([bgc_data], return_proba=True)
        
        processing_time = (time.time() - start_time) * 1000
        
        predictions = [
            PredictionResult(
                bgc_id=p.get("bgc_id"),
                prediction=p["prediction"],
                label=p["label"],
                probability_antibiotic=p["probability_antibiotic"],
                probability_non_antibiotic=p["probability_non_antibiotic"],
                confidence=p["confidence"]
            )
            for p in result["predictions"]
        ]
        
        return PredictionResponse(
            predictions=predictions,
            summary=PredictionSummary(**result["summary"]),
            processing_time_ms=processing_time
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.post(
    "/predict/batch",
    response_model=PredictionResponse,
    tags=["Prediction"],
    dependencies=[Depends(verify_api_key)]
)
async def predict_batch(
    batch: BatchBGCInput,
    predictor: AntibioticPredictor = Depends(get_predictor)
):
    """
    Predict antibiotic potential for multiple BGCs.
    
    Maximum batch size is 1000 BGCs.
    """
    start_time = time.time()
    
    try:
        # Convert inputs to BGC data format
        bgc_data_list = []
        for bgc in batch.bgcs:
            bgc_data = {
                "bgc_id": bgc.bgc_id or f"query_{len(bgc_data_list)}",
                "bgc_types": [bgc.bgc_type],
                "domains": bgc.domain_counts or {},
                "organism": {"name": bgc.organism or "Unknown"},
                "locus_info": {"length": bgc.bgc_length or 0},
                "genes": [{"id": f"gene_{i}"} for i in range(bgc.gene_count or 0)],
                "compounds": []
            }
            bgc_data_list.append(bgc_data)
        
        result = predictor.predict_batch(bgc_data_list)
        
        processing_time = (time.time() - start_time) * 1000
        
        predictions = [
            PredictionResult(
                bgc_id=p.get("bgc_id"),
                prediction=p["prediction"],
                label=p["label"],
                probability_antibiotic=p["probability_antibiotic"],
                probability_non_antibiotic=p["probability_non_antibiotic"],
                confidence=p["confidence"]
            )
            for p in result["predictions"]
        ]
        
        return PredictionResponse(
            predictions=predictions,
            summary=PredictionSummary(**result["summary"]),
            processing_time_ms=processing_time
        )
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.post(
    "/predict/explain",
    response_model=ExplainedPrediction,
    tags=["Prediction"],
    dependencies=[Depends(verify_api_key)]
)
async def predict_with_explanation(
    bgc: BGCInput,
    predictor: AntibioticPredictor = Depends(get_predictor)
):
    """
    Predict with feature importance explanation.
    
    Returns prediction along with top contributing features.
    """
    try:
        # Convert input to BGC data format
        bgc_data = {
            "bgc_id": bgc.bgc_id or "query",
            "bgc_types": [bgc.bgc_type],
            "domains": bgc.domain_counts or {},
            "organism": {"name": bgc.organism or "Unknown"},
            "locus_info": {"length": bgc.bgc_length or 0},
            "genes": [{"id": f"gene_{i}"} for i in range(bgc.gene_count or 0)],
            "compounds": []
        }
        
        result = predictor.predict_single(bgc_data, explain=True)
        
        return ExplainedPrediction(
            bgc_id=result.get("bgc_id"),
            prediction=result["prediction"],
            label=result["label"],
            probability_antibiotic=result["probability_antibiotic"],
            probability_non_antibiotic=result["probability_non_antibiotic"],
            confidence=result["confidence"],
            feature_contributions=result.get("feature_contributions")
        )
        
    except Exception as e:
        logger.error(f"Explained prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.post(
    "/predict/features",
    response_model=PredictionResponse,
    tags=["Prediction"],
    dependencies=[Depends(verify_api_key)]
)
async def predict_from_features(
    data: FeatureInput,
    predictor: AntibioticPredictor = Depends(get_predictor)
):
    """
    Predict from pre-extracted features.
    
    Use this endpoint if you have already extracted features
    using the same feature extraction pipeline.
    """
    import pandas as pd
    
    try:
        features_df = pd.DataFrame([data.features])
        result = predictor.predict(features_df)
        
        predictions = [
            PredictionResult(
                bgc_id=None,
                prediction=p["prediction"],
                label=p["label"],
                probability_antibiotic=p["probability_antibiotic"],
                probability_non_antibiotic=p["probability_non_antibiotic"],
                confidence=p["confidence"]
            )
            for p in result["predictions"]
        ]
        
        return PredictionResponse(
            predictions=predictions,
            summary=PredictionSummary(**result["summary"])
        )
        
    except Exception as e:
        logger.error(f"Feature prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


# ============================================================================
# Run Configuration
# ============================================================================

def create_app() -> FastAPI:
    """Factory function for creating the app."""
    return app


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "src.api.app:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.debug
    )
