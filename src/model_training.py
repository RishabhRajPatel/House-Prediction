import logging
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

from src.config import settings
from src.data_preprocessing import build_preprocessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def train_and_evaluate() -> None:
    """Trains the model, evaluates performance, and serializes the pipeline."""
    try:
        logger.info(f"Loading data from {settings.data_path}")
        df = pd.read_csv(settings.data_path, sep=None, engine='python')
        
        # Drop ID column and Target column from features
        X = df.drop(['Price', 'Property_ID'], axis=1, errors='ignore')
        y = df['Price']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=settings.rf_random_state
        )
        
        pipeline = Pipeline(steps=[
            ('preprocessor', build_preprocessor()),
            ('regressor', RandomForestRegressor(
                n_estimators=settings.rf_n_estimators,
                random_state=settings.rf_random_state,
                n_jobs=-1
            ))
        ])
        
        logger.info("Training pipeline started...")
        pipeline.fit(X_train, y_train)
        
        # Evaluation
        y_pred = pipeline.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        logger.info(f"Model Performance - MAE: ₹{mae:,.2f} | R²: {r2:.3f}")
        
        # Serialization
        joblib.dump(pipeline, settings.model_path)
        logger.info(f"Model successfully saved to {settings.model_path}")
        
    except FileNotFoundError:
        logger.error(f"Dataset not found at {settings.data_path}. Verify the path.")
        raise
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise

if __name__ == "__main__":
    train_and_evaluate()