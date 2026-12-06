
import sys
import time
import io
import csv
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from lab07.src.models import OversizedCNN, StudentCNN


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DEVICE = torch.device("cpu")
BATCH_SIZE = 128
WARMUP_RUNS = 50
TIMED_RUNS = 300

RESULTS_DIR = ROOT_DIR / "lab08" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINTS_DIR = ROOT_DIR / "lab07" / "checkpoints"

available_backends = torch.backends.quantized.supported_engines
backend = "onednn" if "onednn" in available_backends else available_backends[0]
torch.backends.quantized.engine = backend

print("Using quantization backend:", backend)
print("Device:", DEVICE)


# --------------------------------------------------
# 2. Load Fashion-MNIST test dataset
# --------------------------------------------------

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])

test_dataset = datasets.FashionMNIST(
    root=ROOT_DIR / "data",
    train=False,
    download=True,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Test dataset size:", len(test_dataset))


# --------------------------------------------------
# 3. Evaluation functions
# --------------------------------------------------

def evaluate_accuracy(model):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return 100.0 * correct / total


def measure_latency(model):
    model.eval()
    sample = torch.randn(1, 1, 28, 28)

    with torch.no_grad():
        for _ in range(WARMUP_RUNS):
            model(sample)

        start = time.perf_counter()

        for _ in range(TIMED_RUNS):
            model(sample)

        end = time.perf_counter()

    return (end - start) * 1000 / TIMED_RUNS


def measure_size(model):
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.getbuffer().nbytes / (1024 * 1024)


def evaluate_model(model, name):
    accuracy = evaluate_accuracy(model)
    latency = measure_latency(model)
    size = measure_size(model)

    print(f"\n{name}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Latency:  {latency:.4f} ms")
    print(f"Size:     {size:.4f} MB")

    return {
        "model": name,
        "accuracy": accuracy,
        "latency_ms": latency,
        "size_mb": size
    }


# --------------------------------------------------
# 4. Load the pruned CNN
# --------------------------------------------------

print("\nLoading globally pruned CNN...")

pruned_model = OversizedCNN().to(DEVICE)

pruned_checkpoint = torch.load(
    CHECKPOINTS_DIR / "global_90.pth",
    map_location=DEVICE,
    weights_only=True
)

pruned_model.load_state_dict(pruned_checkpoint)
pruned_model.eval()

pruned_quantized = torch.ao.quantization.quantize_dynamic(
    pruned_model,
    {nn.Linear},
    dtype=torch.qint8
)

print("Pruned CNN loaded and quantized successfully.")


# --------------------------------------------------
# 5. Load the distilled Student CNN
# --------------------------------------------------

print("\nLoading distilled Student CNN...")

distilled_model = StudentCNN().to(DEVICE)

distilled_checkpoint = torch.load(
    CHECKPOINTS_DIR / "student_distilled.pth",
    map_location=DEVICE,
    weights_only=True
)

distilled_model.load_state_dict(distilled_checkpoint)
distilled_model.eval()

distilled_quantized = torch.ao.quantization.quantize_dynamic(
    distilled_model,
    {nn.Linear},
    dtype=torch.qint8
)

print("Distilled Student CNN loaded and quantized successfully.")


# --------------------------------------------------
# 6. Evaluate combined models
# --------------------------------------------------

results = []

results.append(
    evaluate_model(pruned_quantized, "Pruned + Dynamic Quantization")
)

results.append(
    evaluate_model(distilled_quantized, "Distilled + Dynamic Quantization")
)


# --------------------------------------------------
# 7. Save results
# --------------------------------------------------

output_file = RESULTS_DIR / "combined_quantization_results.csv"

with open(output_file, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["model", "accuracy", "latency_ms", "size_mb"]
    )
    writer.writeheader()
    writer.writerows(results)

print("\nResults saved to:", output_file)
print("\nTask 5 combined quantization experiment completed.")
