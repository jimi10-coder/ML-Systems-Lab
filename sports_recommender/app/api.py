
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, HTTPException

from sports_recommender.src.recommender import SportsRecommender

from sports_recommender.app.schemas import (
    RecommendationRequest,
    ProductRecommendation,
    RecommendationResponse
)


# ==========================================
# 1. APPLICATION LIFESPAN
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Starting Sports Recommendation API...")
    print("Loading recommendation engine...")

    app.state.recommender = SportsRecommender()

    print("Recommendation engine loaded successfully!")

    yield

    app.state.recommender = None

    print("Sports Recommendation API stopped.")


# ==========================================
# 2. FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="AI-Powered Sports Equipment Recommendation API",
    description=(
        "A content-based recommendation system for sports "
        "equipment using TF-IDF and cosine similarity."
    ),
    version="1.0.0",
    lifespan=lifespan
)


# ==========================================
# 3. ROOT ENDPOINT
# ==========================================

@app.get("/")
def root():

    return {
        "name": "AI-Powered Sports Equipment Recommendation API",
        "version": "1.0.0",
        "description": "Content-based sports equipment recommendation system",
        "endpoints": {
            "health": "/health",
            "sports": "/sports",
            "recommend": "/recommend",
            "documentation": "/docs"
        }
    }

# ==========================================
# 4. HEALTH ENDPOINT
# ==========================================

@app.get("/health")
def health(request: Request):

    recommender = getattr(
        request.app.state,
        "recommender",
        None
    )

    if recommender is None:
        raise HTTPException(
            status_code=503,
            detail="Recommendation engine is not available."
        )

    return {
        "status": "healthy",
        "model_loaded": True,
        "total_products": len(recommender.df),
        "supported_sports": len(recommender.SUPPORTED_SPORTS)
    }

# ==========================================
# 5. SUPPORTED SPORTS ENDPOINT
# ==========================================

@app.get("/sports")
def get_sports():

    sports = SportsRecommender.SUPPORTED_SPORTS

    return {
        "count": len(sports),
        "sports": sports
    }

# ==========================================
# 6. RECOMMENDATION ENDPOINT
# ==========================================

@app.post(
    "/recommend",
    response_model=RecommendationResponse
)
def recommend(
    payload: RecommendationRequest,
    request: Request
):

    # Retrieve the existing recommendation engine
    recommender = getattr(
        request.app.state,
        "recommender",
        None
    )

    if recommender is None:
        raise HTTPException(
            status_code=503,
            detail="Recommendation engine is not available."
        )

    # Generate recommendations
    recommendations = recommender.recommend(
        sport=payload.sport,
        budget=payload.budget,
        preferences=payload.preferences,
        top_k=payload.top_k
    )

    # Convert missing Pandas values into Python None
    records = (
        recommendations.astype(object)
        .where(recommendations.notna(), None)
        .to_dict(orient="records")
    )

    # Validate each recommended product
    products = []

    for record in records:

        if record["features"] is None:
            record["features"] = ""

        product = ProductRecommendation(**record)

        products.append(product)

    # Return the complete response
    return RecommendationResponse(
        count=len(products),
        recommendations=products
    )
