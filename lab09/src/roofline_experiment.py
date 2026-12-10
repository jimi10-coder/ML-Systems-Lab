
import csv
import time
from pathlib import Path

import torch
import matplotlib.pyplot as plt

# Project paths
ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "lab09" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)

# Use the default PyTorch CPU thread count
print("Device: CPU")
print(f"PyTorch CPU threads: {torch.get_num_threads()}")

# --------------------------------------------------
# PART 1: MATRIX MULTIPLICATION
# --------------------------------------------------

matrix_sizes = [128, 256, 512, 1024, 2048]
matrix_results = []

print("\nMATRIX MULTIPLICATION BENCHMARK")
print("--------------------------------")

for n in matrix_sizes:
    a = torch.rand(n, n)
    b = torch.rand(n, n)

    # Warm-up
    for _ in range(2):
        torch.matmul(a, b)

    measurements = []

    for _ in range(5):
        start = time.perf_counter()
        torch.matmul(a, b)
        end = time.perf_counter()
        measurements.append(end - start)

    average_time = sum(measurements) / len(measurements)

    # Matrix multiplication: approximately 2*n^3 FLOPs
    total_flops = 2 * (n ** 3)
    achieved_flops = total_flops / average_time
    achieved_gflops = achieved_flops / 1e9

    matrix_results.append({
        "matrix_size": n,
        "average_time_seconds": average_time,
        "achieved_gflops": achieved_gflops
    })

    print(
        f"Size: {n:4d} | "
        f"Time: {average_time:.6f} s | "
        f"Performance: {achieved_gflops:.4f} GFLOP/s"
    )

# Save matrix results
matrix_csv = RESULTS_DIR / "task5_matrix_results.csv"

with open(matrix_csv, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=matrix_results[0].keys()
    )
    writer.writeheader()
    writer.writerows(matrix_results)

# --------------------------------------------------
# PART 2: ELEMENT-WISE ADDITION
# --------------------------------------------------

print("\nELEMENT-WISE ADDITION BENCHMARK")
print("--------------------------------")

N = 10_000_000

a = torch.rand(N)
b = torch.rand(N)
c = torch.empty(N)

# Warm-up
for _ in range(3):
    torch.add(a, b, out=c)

measurements = []

for _ in range(20):
    start = time.perf_counter()
    torch.add(a, b, out=c)
    end = time.perf_counter()
    measurements.append(end - start)

average_time = sum(measurements) / len(measurements)

# Read a and b, write c: 3 * 4 bytes per element
total_bytes = 3 * 4 * N
bandwidth_gb_s = total_bytes / average_time / 1e9

print(f"Number of elements: {N:,}")
print(f"Average time: {average_time:.6f} seconds")
print(f"Estimated memory bandwidth: {bandwidth_gb_s:.4f} GB/s")

# Save addition result
addition_csv = RESULTS_DIR / "task5_addition_results.csv"

with open(addition_csv, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "number_of_elements",
            "average_time_seconds",
            "estimated_bandwidth_gb_s"
        ]
    )
    writer.writeheader()
    writer.writerow({
        "number_of_elements": N,
        "average_time_seconds": average_time,
        "estimated_bandwidth_gb_s": bandwidth_gb_s
    })

# --------------------------------------------------
# PART 3: PLOTS
# --------------------------------------------------

plt.figure(figsize=(8, 5))
plt.plot(
    [r["matrix_size"] for r in matrix_results],
    [r["achieved_gflops"] for r in matrix_results],
    marker="o"
)
plt.xlabel("Matrix size (N)")
plt.ylabel("Achieved performance (GFLOP/s)")
plt.title("Matrix Multiplication Performance")
plt.grid(True)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "task5_matrix_performance.png", dpi=150)
plt.show()

print("\nAll Task 5 measurements have been saved.")
