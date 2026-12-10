
import sys
import csv
from pathlib import Path

import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT_DIR / "lab07" / "src"))

from models import OversizedCNN

DEVICE = torch.device("cpu")
BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]
WARMUP_RUNS = 10
REPETITIONS = 100

# Load the trained model
model = OversizedCNN().to(DEVICE)
checkpoint = torch.load(
    ROOT_DIR / "lab07" / "checkpoints" / "baseline_cnn.pth",
    map_location=DEVICE
)
model.load_state_dict(checkpoint)
model.eval()

# Load Fashion-MNIST test data
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])

dataset = datasets.FashionMNIST(
    root=str(ROOT_DIR / "data"),
    train=False,
    download=True,
    transform=transform
)

results = []

for batch_size in BATCH_SIZES:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    # Get one representative batch
    images, _ = next(iter(loader))
    images = images.to(DEVICE)

    # Warm-up
    with torch.inference_mode():
        for _ in range(WARMUP_RUNS):
            model(images)

 
    import time
    durations = []

    with torch.inference_mode():
        for _ in range(REPETITIONS):
            start = time.perf_counter()
            model(images)
            durations.append(time.perf_counter() - start)

    average_batch_time = sum(durations) / REPETITIONS
    throughput = batch_size / average_batch_time

    results.append({
        "batch_size": batch_size,
        "average_batch_latency_ms": average_batch_time * 1000,
        "throughput_samples_per_second": throughput
    })

    print(
        f"Batch size: {batch_size:3d} | "
        f"Average latency: {average_batch_time * 1000:.4f} ms | "
        f"Throughput: {throughput:.2f} samples/second"
    )

# Save results
results_dir = ROOT_DIR / "lab09" / "results"
results_dir.mkdir(parents=True, exist_ok=True)

with open(results_dir / "task3_throughput_results.csv", "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

# Plot throughput vs batch size
plt.figure(figsize=(8, 5))
plt.plot(
    [r["batch_size"] for r in results],
    [r["throughput_samples_per_second"] for r in results],
    marker="o"
)
plt.xlabel("Batch size")
plt.ylabel("Throughput (samples/second)")
plt.title("Throughput vs. Batch Size")
plt.xticks(BATCH_SIZES)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(results_dir / "task3_throughput_plot.png", dpi=150)
plt.close()

print("\nResults saved in lab09/results/")
