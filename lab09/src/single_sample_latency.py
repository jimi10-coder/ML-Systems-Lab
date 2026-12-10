
import sys
import time
import json
import csv
import random
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT_DIR / "lab07" / "src"))

from models import OversizedCNN


# 1. Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")

# 2. Load Fashion-MNIST test data
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])

test_dataset = datasets.FashionMNIST(
    root=str(ROOT_DIR / "data"),
    train=False,
    download=True,
    transform=transform
)

# Use one sample for single-image inference
sample, _ = test_dataset[0]
sample = sample.unsqueeze(0).to(DEVICE)

# 3. Load the trained model
model = OversizedCNN().to(DEVICE)

checkpoint_path = ROOT_DIR / "lab07" / "checkpoints" / "baseline_cnn.pth"
checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
model.load_state_dict(checkpoint)
model.eval()

print("Model loaded successfully.")
print("Device:", DEVICE)
print("Input shape:", tuple(sample.shape))

# 4. Measure cold-start latency
with torch.inference_mode():
    start = time.perf_counter()
    model(sample)
    cold_start_ms = (time.perf_counter() - start) * 1000

# 5. Warm-up
with torch.inference_mode():
    for _ in range(10):
        model(sample)

# 6. Measure 100 inference repetitions
latencies = []

with torch.inference_mode():
    for _ in range(100):
        start = time.perf_counter()
        model(sample)
        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies.append(elapsed_ms)

latencies = np.array(latencies)

# 7. Calculate latency percentiles and throughput
p50 = np.percentile(latencies, 50)
p95 = np.percentile(latencies, 95)
p99 = np.percentile(latencies, 99)

total_time_seconds = np.sum(latencies) / 1000
throughput = len(latencies) / total_time_seconds

print("\nSINGLE-SAMPLE BENCHMARK RESULTS")
print("--------------------------------")
print(f"Cold-start latency: {cold_start_ms:.4f} ms")
print(f"p50 latency:        {p50:.4f} ms")
print(f"p95 latency:        {p95:.4f} ms")
print(f"p99 latency:        {p99:.4f} ms")
print(f"Mean latency:       {np.mean(latencies):.4f} ms")
print(f"Throughput:         {throughput:.2f} samples/second")

# 8. Save results
results_dir = ROOT_DIR / "lab09" / "results"
results_dir.mkdir(parents=True, exist_ok=True)

results = {
    "cold_start_ms": float(cold_start_ms),
    "p50_ms": float(p50),
    "p95_ms": float(p95),
    "p99_ms": float(p99),
    "mean_ms": float(np.mean(latencies)),
    "throughput_samples_per_second": float(throughput),
    "warmup_runs": 10,
    "repetitions": 100,
    "seed": SEED,
    "device": str(DEVICE)
}

with open(results_dir / "task2_latency_results.json", "w") as file:
    json.dump(results, file, indent=4)

with open(results_dir / "task2_latency_measurements.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["repetition", "latency_ms"])

    for index, latency in enumerate(latencies, start=1):
        writer.writerow([index, latency])

# 9. Create latency histogram
plt.figure(figsize=(8, 5))
plt.hist(latencies, bins=20, edgecolor="black")
plt.xlabel("Inference latency (ms)")
plt.ylabel("Frequency")
plt.title("Fashion-MNIST CNN - Single-Sample Latency")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(results_dir / "task2_latency_histogram.png", dpi=150)
plt.close()

print("\nResults and histogram saved in lab09/results/")
