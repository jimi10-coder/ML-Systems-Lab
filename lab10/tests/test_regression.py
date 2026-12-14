
from pathlib import Path

import numpy as np
import pytest
import onnxruntime as ort
from torchvision.datasets import FashionMNIST
from torchvision.transforms import Compose, ToTensor, Normalize


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "lab08" / "results" / "baseline_cnn.onnx"
DATASET_PATH = PROJECT_ROOT / "data"

ACCURACY_THRESHOLD = 0.8979
NUMBER_OF_TEST_IMAGES = 1000


def test_model_accuracy_on_fixed_test_images():
    transform = Compose([
        ToTensor(),
        Normalize((0.2860,), (0.3530,))
    ])

    dataset = FashionMNIST(
        root=str(DATASET_PATH),
        train=False,
        download=True,
        transform=transform
    )

    images = []
    labels = []

    for index in range(NUMBER_OF_TEST_IMAGES):
        image, label = dataset[index]
        images.append(image.numpy())
        labels.append(label)

    x_test = np.asarray(images, dtype=np.float32)
    y_test = np.asarray(labels)

    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"]
    )

    input_name = session.get_inputs()[0].name

    logits = session.run(
        None,
        {input_name: x_test}
    )[0]

    predictions = np.argmax(logits, axis=1)
    accuracy = np.mean(predictions == y_test)

    print(f"\nAccuracy on {NUMBER_OF_TEST_IMAGES} test images: {accuracy:.2%}")
    print(f"Required accuracy: {ACCURACY_THRESHOLD:.2%}")

    assert accuracy >= ACCURACY_THRESHOLD, (
        f"Model accuracy {accuracy:.2%} is below "
        f"the required {ACCURACY_THRESHOLD:.2%}"
    )
