import logging
import pandas as pd
import joblib
from src.config import settings
from src.schemas import HousePredictionRequest

logger = logging.getLogger(__name__)

class HousePricePredictor:
    def __init__(self):
        self.model = None
        self.load_model()

    def load_model(self) -> None:
        """Loads the serialized model artifact."""
        try:
            self.model = joblib.load(settings.model_path)
            logger.info("Model loaded successfully into memory.")
        except FileNotFoundError:
            logger.error(f"Model artifact not found at {settings.model_path}")
            raise RuntimeError("Model file missing. Trigger training pipeline first.")
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise

    def predict(self, request_data: HousePredictionRequest) -> float:
        """Transforms validated Pydantic model into DataFrame and predicts."""
        if not self.model:
            raise RuntimeError("Model is not initialized.")
            
        try:
            # Pydantic ke lowercase data ko model ke Capitalized headers mein map karna
            input_df = pd.DataFrame([{
                'Area': request_data.area,
                'Bedrooms': request_data.bedrooms,
                'Bathrooms': request_data.bathrooms,
                'Age': request_data.age,
                'Location': request_data.location,
                'Property_Type': request_data.property_type
            }])
            
            prediction = self.model.predict(input_df)
            return float(prediction[0])
            
        except Exception as e:
            logger.error(f"Prediction error: {str(e)}")
            raise ValueError(f"Failed to generate prediction: {str(e)}")

# Singleton instance to avoid reloading model on every API request
predictor = HousePricePredictor()