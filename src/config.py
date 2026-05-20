import os
from pathlib import Path
from pydantic_settings import BaseSettings

# Project ke root folder ka absolute path nikalne ke liye
ROOT_DIR = Path(__file__).resolve().parent.parent

class Settings(BaseSettings):
    project_name: str = "House Price Prediction API"
    
    # Dono paths yahan define hone chahiye, data aur model dono ke liye
    model_path: str = os.getenv("MODEL_PATH", str(ROOT_DIR / "models" / "house_price_model.joblib"))
    data_path: str = os.getenv("DATA_PATH", str(ROOT_DIR / "data" / "raw" / "house_prices (1).csv"))
    
    # Model Hyperparameters
    rf_n_estimators: int = 100
    rf_random_state: int = 42
    
    class Config:
        env_file = ".env"

settings = Settings()