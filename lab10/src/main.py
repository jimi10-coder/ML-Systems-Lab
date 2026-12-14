
from contextlib import asynccontextmanager
from pathlib import Path
import hashlib

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "lab08" / "results" / "baseline_cnn.onnx"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once when the API starts.
    app.state.session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"]
    )
    yield


app = FastAPI(
    title="Fashion-MNIST Prediction API",
    lifespan=lifespan
)
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = [
        {
            "location": ".".join(str(part) for part in error["loc"]),
            "message": error["msg"]
        }
        for error in exc.errors()
    ]

    return JSONResponse(
        status_code=400,
        content={"detail": errors}
    )

class PredictionRequest(BaseModel):
    image: list[list[float]]

    @field_validator("image")
    @classmethod
    def validate_image(cls, image):
        if len(image) != 28:
            raise ValueError("Image must have exactly 28 rows.")

        if any(len(row) != 28 for row in image):
            raise ValueError("Every image row must contain 28 values.")

        values = np.asarray(image, dtype=np.float32)

        if not np.isfinite(values).all():
            raise ValueError("Image values must be finite numbers.")

        # Expected range after Fashion-MNIST normalization.
        if values.min() < -0.82 or values.max() > 2.03:
            raise ValueError("Image values are outside the normalized range.")

        return image


@app.get("/health")
def health(request: Request):
    return {"status": "healthy", "model_loaded": hasattr(request.app.state, "session")}


@app.post("/predict")
def predict(data: PredictionRequest, request: Request):
    image = np.asarray(data.image, dtype=np.float32)
    image = image.reshape(1, 1, 28, 28)

    session = request.app.state.session
    input_name = session.get_inputs()[0].name

    try:
        logits = session.run(
            None,
            {input_name: image}
        )[0][0]
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {error}"
        )

    # Convert model outputs into probabilities.
    exp_values = np.exp(logits - np.max(logits))
    probabilities = exp_values / exp_values.sum()

    prediction = int(np.argmax(probabilities))

    image_hash = hashlib.sha256(image.tobytes()).hexdigest()

    return {
        "prediction": prediction,
        "probabilities": probabilities.tolist(),
        "confidence": float(probabilities[prediction]),
        "input_hash": image_hash
    }
