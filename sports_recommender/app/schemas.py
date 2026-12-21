
from pydantic import BaseModel, Field, ConfigDict, field_validator

from sports_recommender.src.recommender import SportsRecommender


# ==========================================
# 1. REQUEST SCHEMA
# ==========================================

class RecommendationRequest(BaseModel):

    model_config = ConfigDict(
        strict=True,
        extra="forbid"
    )

    sport: str
    budget: float = Field(ge=0, allow_inf_nan=False)
    preferences: str
    top_k: int = Field(default=5, gt=0)

    @field_validator("sport")
    @classmethod
    def validate_sport(cls, value: str) -> str:

        value = value.strip().lower()

        if value not in SportsRecommender.SUPPORTED_SPORTS:
            raise ValueError(f"Unsupported sport: {value}")

        return value

    @field_validator("preferences")
    @classmethod
    def validate_preferences(cls, value: str) -> str:

        value = value.strip()

        if not value:
            raise ValueError("Preferences cannot be empty.")

        return value


# ==========================================
# 2. PRODUCT RESPONSE SCHEMA
# ==========================================

class ProductRecommendation(BaseModel):

    product_id: str
    title: str
    sport: str
    brand: str
    price: float = Field(gt=0, allow_inf_nan=False)
    features: str

    average_rating: float | None = Field(
        default=None,
        ge=0,
        le=5
    )

    rating_number: int | None = Field(
        default=None,
        ge=0
    )

    similarity_score: float = Field(
        gt=0,
        le=1.000000001
    )


# ==========================================
# 3. COMPLETE RESPONSE SCHEMA
# ==========================================

class RecommendationResponse(BaseModel):

    count: int = Field(ge=0)

    recommendations: list[ProductRecommendation]
