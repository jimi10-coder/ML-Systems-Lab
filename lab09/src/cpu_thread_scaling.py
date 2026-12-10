
import sys
import csv
from pathlib import Path
import time

import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# Project paths
ROOT_DIR = Path(__file__).resolve().parents[2]
LAB07_SRC = ROOT_DIR / "lab07" / "src"
CHECKPOINT_PATH = ROOT_DIR / "lab07" / "checkpoints" / "baseline_cnn.pth"
RESULTS_DIR = ROOT_DIR / "lab09" / "results"

sys.path.append(str(LAB07_SRC))
from models import OversizedCNN

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Reproducibility
torch.manual_seed(42)

# Remember PyTorch's default maximum thread count
max_threads = torch.get_num_threads()

thread_counts = sorted(set([1, 2, 4, 8, max_threads]))

# Load one Fashion-MNIST test image
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])

test_dataset = torchvision.datasets.FashionMNIST(
    root=str(ROOT_DIR / "data"),
    train=False,
    download=True,
    transform=transform
)

sample, _ = test_dataset[0]
sample = sample.unsqueeze(0)

# Load model
model = OversizedCNN()
model.load_state_dict(
    torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
)
model.eval()

print("Model loaded successfully.")
print(f"Maximum PyTorch thread count: {max_threads}")
print(f"Thread counts to test: {thread_counts}")
print(f"Input shape: {tuple(sample.shape)}")

results = []

# Test each thread count
for num_threads in thread_counts:
    torch.set_num_threads(num_threads)

    # Warm-up
    with torch.inference_mode():
        for _ in range(10):
            model(sample)

    # Measurements
    measurements = []

    with torch.inference_mode():
        for _ in range(100):
            start = time.perf_counter()
            model(sample)
            end = time.perf_counter()

            measurements.append((end - start) * 1000)

    average_latency = sum(measurements) / len(measurements)

    results.append({
        "threads": num_threads,
        "average_latency_ms": average_latency
    })

    print(
        f"Threads: {num_threads:2d} | "
        f"Average latency: {average_latency:.4f} ms"
    )

# Calculate speedup relative to one thread
baseline_latency = results[0]["average_latency_ms"]

for result in results:
    result["measured_speedup"] = (
        baseline_latency / result["average_latency_ms"]
    )
    result["ideal_speedup"] = result["threads"]

# Save CSV
csv_path = RESULTS_DIR / "task4_thread_scaling_results.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

# Plot measured speedup and ideal linear speedup
threads = [r["threads"] for r in results]
measured = [r["measured_speedup"] for r in results]
ideal = [r["ideal_speedup"] for r in results]

plt.figure(figsize=(8, 5))
plt.plot(threads, measured, marker="o", label="Measured speedup")
plt.plot(threads, ideal, marker="s", linestyle="--",
         label="Ideal linear speedup")

plt.xlabel("Number of CPU threads")
plt.ylabel("Speedup")
plt.title("CPU Thread Scaling – Fashion-MNIST CNN")
plt.xticks(threads)
plt.grid(True)
plt.legend()
plt.tight_layout()

plot_path = RESULTS_DIR / "task4_thread_scaling_plot.png"
plt.savefig(plot_path, dpi=150)
plt.show()

print("\nResults saved in lab09/results/")
