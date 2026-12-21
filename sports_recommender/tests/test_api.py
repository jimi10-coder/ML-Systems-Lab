
import pytest

from fastapi.testclient import TestClient

from sports_recommender.app.api import app
from sports_recommender.src.recommender import SportsRecommender


# ==========================================
# TEST FIXTURE
# ==========================================

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


# ==========================================
# DEFAULT VALID REQUEST
# ==========================================

VALID_REQUEST = {
    "sport": "running",
    "budget": 100,
    "preferences": "lightweight comfortable running shoes",
    "top_k": 5
}


# ==========================================
# 1. ROOT ENDPOINT
# ==========================================

def test_root(client):
    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["version"] == "1.0.0"
    assert data["endpoints"]["recommend"] == "/recommend"


# ==========================================
# 2. HEALTH ENDPOINT
# ==========================================

def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["total_products"] == 100
    assert data["supported_sports"] == 10


# ==========================================
# 3. SUPPORTED SPORTS
# ==========================================

def test_supported_sports(client):
    response = client.get("/sports")

    assert response.status_code == 200

    data = response.json()

    assert data["count"] == 10
    assert data["sports"] == SportsRecommender.SUPPORTED_SPORTS
    assert len(set(data["sports"])) == 10


# ==========================================
# 4. VALID RECOMMENDATIONS
# ==========================================

def test_valid_recommendations(client):
    response = client.post(
        "/recommend",
        json=VALID_REQUEST
    )

    assert response.status_code == 200

    data = response.json()
    products = data["recommendations"]

    assert data["count"] == 5
    assert len(products) == 5

    assert all(
        product["sport"] == "running"
        for product in products
    )

    assert all(
        product["price"] <= 100
        for product in products
    )

    scores = [
        product["similarity_score"]
        for product in products
    ]

    assert scores == sorted(scores, reverse=True)

    assert all(
        0 < score <= 1.000000001
        for score in scores
    )

    expected_ids = [
        "P0001",
        "P0006",
        "P0005",
        "P0010",
        "P0002"
    ]

    actual_ids = [
        product["product_id"]
        for product in products
    ]

    assert actual_ids == expected_ids

    assert scores == pytest.approx(
        [0.830123, 0.444032, 0.434666,
         0.432753, 0.391946],
        abs=0.000001
    )


# ==========================================
# 5. CONSISTENCY
# ==========================================

def test_consistency(client):
    first = client.post(
        "/recommend",
        json=VALID_REQUEST
    )

    second = client.post(
        "/recommend",
        json=VALID_REQUEST
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json() == second.json()


# ==========================================
# 6. ALL SUPPORTED SPORTS
# ==========================================

@pytest.mark.parametrize(
    "sport",
    SportsRecommender.SUPPORTED_SPORTS
)
def test_all_sports(client, sport):
    payload = {
        "sport": sport,
        "budget": 200,
        "preferences": sport,
        "top_k": 5
    }

    response = client.post(
        "/recommend",
        json=payload
    )

    assert response.status_code == 200

    data = response.json()

    assert 0 < data["count"] <= 5
    assert data["count"] == len(data["recommendations"])

    assert all(
        product["sport"] == sport
        for product in data["recommendations"]
    )


# ==========================================
# 7. INVALID BUDGET
# ==========================================

@pytest.mark.parametrize(
    "budget",
    [-100, "100", True]
)
def test_invalid_budget(client, budget):
    payload = {
        **VALID_REQUEST,
        "budget": budget
    }

    response = client.post(
        "/recommend",
        json=payload
    )

    assert response.status_code == 422

    assert any(
        error["loc"] == ["body", "budget"]
        for error in response.json()["detail"]
    )


# ==========================================
# 8. UNSUPPORTED SPORT
# ==========================================

def test_invalid_sport(client):
    payload = {
        **VALID_REQUEST,
        "sport": "chess"
    }

    response = client.post(
        "/recommend",
        json=payload
    )

    assert response.status_code == 422

    assert any(
        error["loc"] == ["body", "sport"]
        for error in response.json()["detail"]
    )


# ==========================================
# 9. EMPTY PREFERENCES
# ==========================================

@pytest.mark.parametrize(
    "preferences",
    ["", "   "]
)
def test_empty_preferences(client, preferences):
    payload = {
        **VALID_REQUEST,
        "preferences": preferences
    }

    response = client.post(
        "/recommend",
        json=payload
    )

    assert response.status_code == 422


# ==========================================
# 10. INVALID TOP K
# ==========================================

@pytest.mark.parametrize(
    "top_k",
    [0, -5, 2.5]
)
def test_invalid_top_k(client, top_k):
    payload = {
        **VALID_REQUEST,
        "top_k": top_k
    }

    response = client.post(
        "/recommend",
        json=payload
    )

    assert response.status_code == 422


# ==========================================
# 11. EMPTY RECOMMENDATIONS
# ==========================================

def test_empty_recommendations(client):
    payload = {
        **VALID_REQUEST,
        "budget": 5
    }

    response = client.post(
        "/recommend",
        json=payload
    )

    assert response.status_code == 200

    assert response.json() == {
        "count": 0,
        "recommendations": []
    }


# ==========================================
# 12. UNKNOWN VOCABULARY
# ==========================================

def test_unknown_vocabulary(client):
    payload = {
        **VALID_REQUEST,
        "preferences": "xyzabc qwertyxyz"
    }

    response = client.post(
        "/recommend",
        json=payload
    )

    assert response.status_code == 200

    assert response.json() == {
        "count": 0,
        "recommendations": []
    }


# ==========================================
# 13. MISSING REQUIRED FIELD
# ==========================================

def test_missing_field(client):
    payload = VALID_REQUEST.copy()

    del payload["budget"]

    response = client.post(
        "/recommend",
        json=payload
    )

    assert response.status_code == 422


# ==========================================
# 14. UNEXPECTED FIELD
# ==========================================

def test_unexpected_field(client):
    payload = {
        **VALID_REQUEST,
        "salary": 2000
    }

    response = client.post(
        "/recommend",
        json=payload
    )

    assert response.status_code == 422


# ==========================================
# 15. INCORRECT HTTP METHOD
# ==========================================

def test_incorrect_http_method(client):
    response = client.get("/recommend")

    assert response.status_code == 405
