
import sys
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import onnxruntime as ort
from torchvision import datasets, transforms

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from lab07.src.models import OversizedCNN


# Configuration
CHECKPOINT_PATH = ROOT_DIR / "lab07" / "checkpoints" / "baseline_cnn.pth"
ONNX_PATH = ROOT_DIR / "lab08" / "results" / "baseline_cnn.onnx"
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "lab09" / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

WARMUP_RUNS = 10
TIMED_RUNS = 100
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(10)
torch.set_num_interop_threads(1)


def percentile_results(times):
    return {
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "p99_ms": float(np.percentile(times, 99)),
        "mean_ms": float(np.mean(times)),
        "throughput_samples_per_second": float(1000 / np.mean(times)),
    }


def benchmark_pytorch(model, image):
    times = []

    with torch.inference_mode():
        for _ in range(WARMUP_RUNS):
            model(image)

        for _ in range(TIMED_RUNS):
            start = time.perf_counter()
            model(image)
            end = time.perf_counter()
            times.append((end - start) * 1000)

    return percentile_results(times)


def benchmark_onnx(session, input_name, image):
    times = []

    for _ in range(WARMUP_RUNS):
        session.run(None, {input_name: image})

    for _ in range(TIMED_RUNS):
        start = time.perf_counter()
        session.run(None, {input_name: image})
        end = time.perf_counter()
        times.append((end - start) * 1000)

    return percentile_results(times)


def main():
    print("Loading Fashion-MNIST test data...")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))
    ])

    test_dataset = datasets.FashionMNIST(
        root=str(DATA_DIR),
        train=False,
        download=True,
        transform=transform
    )

    image, label = test_dataset[0]
    pytorch_input = image.unsqueeze(0)
    onnx_input = pytorch_input.numpy().astype(np.float32)

    print("Test image shape:", tuple(pytorch_input.shape))
    print("Expected class:", label)

    print("\nLoading PyTorch model...")

    model = OversizedCNN()

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()

    print("PyTorch model loaded.")

    print("\nLoading ONNX Runtime model...")

    session = ort.InferenceSession(
        str(ONNX_PATH),
        providers=["CPUExecutionProvider"]
    )

    input_name = session.get_inputs()[0].name

    print("ONNX model loaded.")

    print("\nChecking output agreement...")

    with torch.inference_mode():
        pytorch_output = model(pytorch_input).numpy()

    onnx_output = session.run(
        None,
        {input_name: onnx_input}
    )[0]

    max_error = float(np.max(np.abs(pytorch_output - onnx_output)))

    print(f"Maximum absolute error: {max_error:.10f}")

    if max_error > 1e-4:
        raise RuntimeError("PyTorch and ONNX outputs do not match.")

    print("\nBenchmarking PyTorch...")

    pytorch_results = benchmark_pytorch(model, pytorch_input)

    print("\nBenchmarking ONNX Runtime...")

    onnx_results = benchmark_onnx(session, input_name, onnx_input)

    comparison = {
        "PyTorch": pytorch_results,
        "ONNX Runtime": onnx_results
    }

    print("\nResults:")
    print(json.dumps(comparison, indent=4))

    df = pd.DataFrame(comparison).T
    df.index.name = "Framework"
    df.to_csv(RESULTS_DIR / "task7_comparison.csv")

    with open(
        RESULTS_DIR / "task7_comparison.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            {
                "maximum_absolute_error": max_error,
                "tolerance": 1e-4,
                "results": comparison
            },
            file,
            indent=4
        )

    print("\nTask 7 results saved successfully.")


if __name__ == "__main__":
    main()
