
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from lab10.src.main import app, PredictionRequest


def make_valid_image():
    """Create a valid 28x28 test image."""
    return [[0.0 for _ in range(28)] for _ in range(28)]


# 1. Input validation tests

def test_valid_image_is_accepted():
    request = PredictionRequest(image=make_valid_image())
    assert len(request.image) == 28
    assert len(request.image[0]) == 28


def test_wrong_number_of_rows_is_rejected():
    with pytest.raises(ValidationError):
        PredictionRequest(image=[[0.0, 0.0]])


def test_wrong_number_of_columns_is_rejected():
    image = make_valid_image()
    image[0] = [0.0, 0.0]

    with pytest.raises(ValidationError):
        PredictionRequest(image=image)


def test_values_outside_normalized_range_are_rejected():
    image = make_valid_image()
    image[0][0] = 5.0

    with pytest.raises(ValidationError):
        PredictionRequest(image=image)


# 2. API tests

def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_predict_endpoint():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={"image": make_valid_image()}
        )

    assert response.status_code == 200

    result = response.json()

    assert 0 <= result["prediction"] <= 9
    assert len(result["probabilities"]) == 10
    assert abs(sum(result["probabilities"]) - 1.0) < 1e-5
    assert 0 <= result["confidence"] <= 1
    assert len(result["input_hash"]) == 64


def test_invalid_image_returns_http_400():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={"image": [[0.0, 0.0]]}
        )

    assert response.status_code == 400
