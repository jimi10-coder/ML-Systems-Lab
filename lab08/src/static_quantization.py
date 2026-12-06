
import copy
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from lab07.src.models import OversizedCNN

from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DEVICE = torch.device("cpu")
BACKEND = "onednn"

CHECKPOINT_PATH = ROOT_DIR / "lab07" / "checkpoints" / "baseline_cnn.pth"
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "lab08" / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CALIBRATION_SIZE = 500
BATCH_SIZE = 64
WARMUP_RUNS = 50
TIMED_RUNS = 300

torch.backends.quantized.engine = BACKEND

print("PyTorch version:", torch.__version__)
print("Backend:", BACKEND)
print("Device:", DEVICE)


# --------------------------------------------------
# 2. Load Fashion-MNIST
# --------------------------------------------------

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])

train_dataset = datasets.FashionMNIST(
    root=str(DATA_DIR),
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.FashionMNIST(
    root=str(DATA_DIR),
    train=False,
    download=True,
    transform=transform
)

# Select 500 random training images for calibration
generator = torch.Generator().manual_seed(42)
random_indices = torch.randperm(
    len(train_dataset),
    generator=generator
)[:CALIBRATION_SIZE].tolist()

calibration_dataset = Subset(train_dataset, random_indices)

calibration_loader = DataLoader(
    calibration_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=128,
    shuffle=False,
    num_workers=0
)

print("\nTraining dataset:", len(train_dataset))
print("Calibration images:", len(calibration_dataset))
print("Test dataset:", len(test_dataset))


# --------------------------------------------------
# 3. Load baseline CNN
# --------------------------------------------------

print("\nLoading baseline model...")

original_model = OversizedCNN().to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True
)

if "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
else:
    state_dict = checkpoint

original_model.load_state_dict(state_dict)
original_model.eval()

print("Baseline model loaded successfully.")


# --------------------------------------------------
# 4. Evaluation function
# --------------------------------------------------

def evaluate_accuracy(model, loader):
    model.eval()

    correct = 0
    total = 0

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return 100.0 * correct / total


# --------------------------------------------------
# 5. Latency measurement
# --------------------------------------------------

def measure_latency(model):
    model.eval()

    sample = torch.randn(1, 1, 28, 28)

    with torch.inference_mode():

        for _ in range(WARMUP_RUNS):
            model(sample)

        start = time.perf_counter()

        for _ in range(TIMED_RUNS):
            model(sample)

        end = time.perf_counter()

    return ((end - start) / TIMED_RUNS) * 1000


# --------------------------------------------------
# 6. Model size measurement
# --------------------------------------------------

def measure_model_size(model, filename):
    path = RESULTS_DIR / filename

    torch.save(model.state_dict(), path)

    return path.stat().st_size / (1024 * 1024)


# --------------------------------------------------
# 7. Evaluate original model
# --------------------------------------------------

print("\nEvaluating original model...")

original_accuracy = evaluate_accuracy(
    original_model,
    test_loader
)

original_latency = measure_latency(original_model)

original_size = measure_model_size(
    original_model,
    "static_original.pth"
)

print("\nOriginal model:")
print(f"Accuracy: {original_accuracy:.2f}%")
print(f"Latency:  {original_latency:.4f} ms")
print(f"Size:     {original_size:.4f} MB")


# --------------------------------------------------
# 8. Prepare model for static quantization
# --------------------------------------------------

print("\nPreparing model for static quantization...")

model_to_quantize = copy.deepcopy(original_model).eval()

qconfig_mapping = get_default_qconfig_mapping(BACKEND)

example_inputs = (torch.randn(1, 1, 28, 28),)

prepared_model = prepare_fx(
    model_to_quantize,
    qconfig_mapping,
    example_inputs
)

print("Model prepared successfully.")


# --------------------------------------------------
# 9. Calibration using 500 training images
# --------------------------------------------------

print("\nStarting calibration...")

prepared_model.eval()

with torch.inference_mode():
    for images, _ in calibration_loader:
        prepared_model(images)

print("Calibration completed.")
print("Images used for calibration:", CALIBRATION_SIZE)


# --------------------------------------------------
# 10. Convert to static quantized model
# --------------------------------------------------

print("\nConverting model...")

quantized_model = convert_fx(prepared_model)
quantized_model.eval()

print("Static quantization completed.")


# --------------------------------------------------
# 11. Evaluate static quantized model
# --------------------------------------------------

print("\nEvaluating static quantized model...")

quantized_accuracy = evaluate_accuracy(
    quantized_model,
    test_loader
)

quantized_latency = measure_latency(quantized_model)

quantized_size = measure_model_size(
    quantized_model,
    "static_quantized.pth"
)

print("\nStatic quantized model:")
print(f"Accuracy: {quantized_accuracy:.2f}%")
print(f"Latency:  {quantized_latency:.4f} ms")
print(f"Size:     {quantized_size:.4f} MB")


# --------------------------------------------------
# 12. Save comparison results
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
        "Model": "Static Quantization",
        "Backend": BACKEND,
        "Accuracy (%)": quantized_accuracy,
        "Latency (ms)": quantized_latency,
        "Size (MB)": quantized_size
    }
])

csv_path = RESULTS_DIR / "static_quantization_results.csv"

results.to_csv(csv_path, index=False)

print("\nComparison results:")
print(results.to_string(index=False))

print("\nResults saved to:", csv_path)
print("\nStatic quantization experiment completed!")
