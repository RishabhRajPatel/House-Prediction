from pydantic import BaseModel, Field, ConfigDict

class HousePredictionRequest(BaseModel):
    area: float = Field(..., gt=0, description="Property area in square feet")
    bedrooms: int = Field(..., gt=0, le=20, description="Number of bedrooms")
    bathrooms: int = Field(..., gt=0, le=15, description="Number of bathrooms")
    age: int = Field(..., ge=0, description="Age of the property in years")
    location: str = Field(..., min_length=2, description="City area or neighborhood")
    property_type: str = Field(..., description="Type of property (e.g., Apartment, Villa)")
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "area": 1200.5,
                "bedrooms": 3,
                "bathrooms": 2,
                "age": 5,
                "location": "City Center",
                "property_type": "Apartment"
            }
        }
    )

class HousePredictionResponse(BaseModel):
    predicted_price: float
    currency: str = "INR"
    model_version: str = "1.0.0"