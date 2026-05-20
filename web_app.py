import logging
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from src.schemas import HousePredictionRequest, HousePredictionResponse
from src.model_inference import predictor

# Configure API logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("API")

app = FastAPI(
    title="House Price Prediction API",
    description="Production-grade ML inference API",
    version="1.0.0"
)

@app.post("/api/v1/predict", response_model=HousePredictionResponse)
async def predict_price(request: HousePredictionRequest):
    """
    Accepts property details and returns a predicted market price.
    Input validation is handled automatically by Pydantic.
    """
    logger.info(f"Incoming prediction request for area: {request.area}")
    
    try:
        predicted_value = predictor.predict(request)
        
        return HousePredictionResponse(
            predicted_price=round(predicted_value, 2)
        )
        
    except ValueError as ve:
        logger.error(f"Validation/Processing error: {str(ve)}")
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"Internal server error: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error during prediction.")

@app.get("/health")
async def health_check():
    """System readiness probe for container orchestration (e.g., Kubernetes)."""
    if predictor.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "healthy", "model_loaded": True}