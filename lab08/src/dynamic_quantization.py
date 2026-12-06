
import copy
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Add the project root to Python's import path
ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from lab07.src.models import OversizedCNN


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------


CHECKPOINT_PATH = ROOT_DIR / "lab07" / "checkpoints" / "baseline_cnn.pth"
RESULTS_DIR = ROOT_DIR / "lab08" / "results"
DATA_DIR = ROOT_DIR / "data"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 128
WARMUP_RUNS = 50
TIMED_RUNS = 300

DEVICE = torch.device("cpu")


# --------------------------------------------------
# 2. Select a supported quantization backend
# --------------------------------------------------

available_backends = torch.backends.quantized.supported_engines

print("Available quantization backends:", available_backends)

if "onednn" in available_backends:
    BACKEND = "onednn"
elif "fbgemm" in available_backends:
    BACKEND = "fbgemm"
elif "qnnpack" in available_backends:
    BACKEND = "qnnpack"
else:
    raise RuntimeError(
        "No supported quantization backend was found."
    )

torch.backends.quantized.engine = BACKEND

print("Using quantization backend:", BACKEND)
print("Using device:", DEVICE)


# --------------------------------------------------
# 3. Load the Fashion-MNIST test dataset
# --------------------------------------------------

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

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Test dataset size:", len(test_dataset))


# --------------------------------------------------
# 4. Load the baseline model
# --------------------------------------------------

print("\nLoading baseline CNN...")

original_model = OversizedCNN().to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True
)

# Support either a direct state dictionary or a checkpoint
# containing the model weights under "model_state_dict".
if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
else:
    state_dict = checkpoint

original_model.load_state_dict(state_dict)
original_model.eval()

print("Baseline model loaded successfully.")


# --------------------------------------------------
# 5. Evaluation function
# --------------------------------------------------

def evaluate_accuracy(model, data_loader):
    model.eval()

    correct = 0
    total = 0

    with torch.inference_mode():
        for images, labels in data_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            # If the model returns multiple outputs,
            # use the first output as the class predictions.
            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return 100.0 * correct / total


# --------------------------------------------------
# 6. Measure batch-one inference latency
# --------------------------------------------------

def measure_latency(model):
    model.eval()

    sample = torch.randn(1, 1, 28, 28).to(DEVICE)

    with torch.inference_mode():

        # Warm-up runs
        for _ in range(WARMUP_RUNS):
            model(sample)

        # Timed runs
        start_time = time.perf_counter()

        for _ in range(TIMED_RUNS):
            model(sample)

        end_time = time.perf_counter()

    average_latency = (
        (end_time - start_time) / TIMED_RUNS
    ) * 1000

    return average_latency


# --------------------------------------------------
# 7. Measure saved model size
# --------------------------------------------------

def measure_model_size(model, filename):
    path = RESULTS_DIR / filename

    torch.save(model.state_dict(), path)

    size_mb = path.stat().st_size / (1024 * 1024)

    return size_mb


# --------------------------------------------------
# 8. Evaluate original model
# --------------------------------------------------

print("\nEvaluating original model...")

original_accuracy = evaluate_accuracy(
    original_model,
    test_loader
)

original_latency = measure_latency(original_model)

original_size = measure_model_size(
    original_model,
    "dynamic_original.pth"
)

print("Original model results:")
print(f"Accuracy: {original_accuracy:.2f}%")
print(f"Latency:  {original_latency:.4f} ms")
print(f"Size:     {original_size:.4f} MB")


# --------------------------------------------------
# 9. Apply dynamic quantization
# --------------------------------------------------

print("\nApplying dynamic quantization...")

quantized_model = torch.ao.quantization.quantize_dynamic(
    copy.deepcopy(original_model),
    {nn.Linear},
    dtype=torch.qint8
)

quantized_model.eval()

print("Dynamic quantization completed.")


# --------------------------------------------------
# 10. Evaluate quantized model
# --------------------------------------------------

print("\nEvaluating dynamically quantized model...")

quantized_accuracy = evaluate_accuracy(
    quantized_model,
    test_loader
)

quantized_latency = measure_latency(quantized_model)

quantized_size = measure_model_size(
    quantized_model,
    "dynamic_quantized.pth"
)

print("Quantized model results:")
print(f"Accuracy: {quantized_accuracy:.2f}%")
print(f"Latency:  {quantized_latency:.4f} ms")
print(f"Size:     {quantized_size:.4f} MB")


# --------------------------------------------------
# 11. Save comparison results
# --------------------------------------------------

results = pd.DataFrame([
    {
        "Model": "Original",
        "Backend": BACKEND,
        "Accuracy (%)": original_accuracy,
        "Latency (ms)": original_latency,
        "Size (MB)": original_size
    },
    {
        "Model": "Dynamic Quantization",
        "Backend": BACKEND,
        "Accuracy (%)": quantized_accuracy,
        "Latency (ms)": quantized_latency,
        "Size (MB)": quantized_size
    }
])

csv_path = RESULTS_DIR / "dynamic_quantization_results.csv"

results.to_csv(csv_path, index=False)

print("\nComparison results:")
print(results.to_string(index=False))

print("\nResults saved to:", csv_path)
print("\nDynamic quantization experiment completed!")
