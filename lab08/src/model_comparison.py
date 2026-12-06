
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "lab08" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Measurements collected in Labs 07 and 08.
# Pruned size uses the sparse representation reported in Lab 07.
results = [
    {
        "model": "Baseline",
        "accuracy": 91.79,
        "latency_ms": 1.0607,
        "size_mb": 4.4796,
    },
    {
        "model": "Pruned (Global 90%)",
        "accuracy": 92.37,
        "latency_ms": 0.8071,
        "size_mb": 3.2370,
    },
    {
        "model": "Distilled",
        "accuracy": 90.83,
        "latency_ms": 0.8666,
        "size_mb": 0.3328,
    },
    {
        "model": "Dynamic Quantization",
        "accuracy": 91.80,
        "latency_ms": 1.1191,
        "size_mb": 2.1824,
    },
    {
        "model": "Static Quantization",
        "accuracy": 91.91,
        "latency_ms": 4.2867,
        "size_mb": 1.1391,
    },
    {
        "model": "Pruned + Dynamic Quantization",
        "accuracy": 92.35,
        "latency_ms": 1.4419,
        "size_mb": 2.1818,
    },
    {
        "model": "Distilled + Dynamic Quantization",
        "accuracy": 90.84,
        "latency_ms": 0.8624,
        "size_mb": 0.1176,
    },
]

df = pd.DataFrame(results)

# Save the comparison table.
csv_path = RESULTS_DIR / "model_comparison.csv"
df.to_csv(csv_path, index=False)

print("\nMODEL COMPARISON")
print(df.to_string(index=False))

# Accuracy versus latency.
plt.figure(figsize=(10, 6))

plt.scatter(
    df["latency_ms"],
    df["accuracy"],
    s=90
)

for _, row in df.iterrows():
    plt.annotate(
        row["model"],
        (row["latency_ms"], row["accuracy"]),
        xytext=(5, 6),
        textcoords="offset points",
        fontsize=8
    )

plt.xlabel("Inference Latency (ms)")
plt.ylabel("Test Accuracy (%)")
plt.title("Model Accuracy vs Inference Latency")
plt.grid(True)
plt.tight_layout()

accuracy_latency_path = RESULTS_DIR / "accuracy_vs_latency.png"
plt.savefig(accuracy_latency_path, dpi=300)
plt.close()

# Model size comparison.
plt.figure(figsize=(11, 6))

plt.bar(
    df["model"],
    df["size_mb"]
)

plt.xlabel("Model")
plt.ylabel("Model Size (MB)")
plt.title("Model Size Comparison")
plt.xticks(rotation=35, ha="right")
plt.grid(axis="y")
plt.tight_layout()

size_path = RESULTS_DIR / "model_size_comparison.png"
plt.savefig(size_path, dpi=300)
plt.close()

# Accuracy comparison.
plt.figure(figsize=(11, 6))

plt.bar(
    df["model"],
    df["accuracy"]
)

plt.xlabel("Model")
plt.ylabel("Test Accuracy (%)")
plt.title("Model Accuracy Comparison")
plt.xticks(rotation=35, ha="right")
plt.grid(axis="y")
plt.tight_layout()

accuracy_path = RESULTS_DIR / "model_accuracy_comparison.png"
plt.savefig(accuracy_path, dpi=300)
plt.close()

print("\nFiles saved:")
print(csv_path)
print(accuracy_latency_path)
print(size_path)
print(accuracy_path)

