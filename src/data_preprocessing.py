import logging
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

logger = logging.getLogger(__name__)

def build_preprocessor() -> ColumnTransformer:
    """Constructs the data preprocessing pipeline."""
    try:
        # Puraane lowercase names ko replace karein
        numeric_features = ['Area', 'Bedrooms', 'Bathrooms', 'Age']
        categorical_features = ['Location', 'Property_Type']
        
        numeric_transformer = Pipeline(steps=[
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        
        logger.info("Preprocessing pipeline built successfully.")
        return preprocessor
        
    except Exception as e:
        logger.error(f"Failed to build preprocessor: {str(e)}")
        raise