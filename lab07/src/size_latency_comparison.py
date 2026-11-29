
import os
import sys
import csv
import time

import torch
import torch.nn as nn

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models import OversizedCNN


DEVICE = torch.device("cpu")

MODELS = {
    "Baseline": "lab07/checkpoints/baseline_cnn.pth",
    "Global 90%": "lab07/checkpoints/global_90.pth",
    "Structured 50%": "lab07/checkpoints/structured_50.pth"
}


def get_file_size(path):
    return os.path.getsize(path) / (1024 * 1024)


def measure_latency(model):
    model.eval()
    sample = torch.randn(1, 1, 28, 28)

    # Warm-up
    with torch.no_grad():
        for _ in range(50):
            model(sample)

        # Measure repeated inference
        repetitions = 300
        start = time.perf_counter()

        for _ in range(repetitions):
            model(sample)

        elapsed = time.perf_counter() - start

    return (elapsed / repetitions) * 1000


def create_sparse_checkpoint(state_dict, output_path):
    sparse_state = {}

    for name, tensor in state_dict.items():
        # Convert convolutional and linear weight matrices to sparse COO.
        if name.endswith(".weight") and tensor.ndim >= 2:
            sparse_state[name] = tensor.to_sparse_coo()
        else:
            sparse_state[name] = tensor

    torch.save(sparse_state, output_path)


results = []

os.makedirs("lab07/results", exist_ok=True)

for model_name, checkpoint_path in MODELS.items():
    print(f"\n========== {model_name} ==========")

    # Load dense checkpoint
    state_dict = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model = OversizedCNN().to(DEVICE)
    model.load_state_dict(state_dict)

    # Measure dense inference latency
    latency = measure_latency(model)

    # Dense checkpoint size
    dense_size = get_file_size(checkpoint_path)

    # Save the same weights in sparse COO format
    sparse_path = (
        "lab07/results/"
        + model_name.lower().replace(" ", "_").replace("%", "")
        + "_sparse.pth"
    )

    create_sparse_checkpoint(state_dict, sparse_path)
    sparse_size = get_file_size(sparse_path)

    # Count zeros in convolutional and linear weights
    total_weights = 0
    zero_weights = 0

    for name, tensor in state_dict.items():
        if name.endswith(".weight") and tensor.ndim >= 2:
            total_weights += tensor.numel()
            zero_weights += (tensor == 0).sum().item()

    sparsity = zero_weights / total_weights

    print(f"Weight sparsity: {sparsity:.2%}")
    print(f"Dense checkpoint size: {dense_size:.2f} MB")
    print(f"Sparse checkpoint size: {sparse_size:.2f} MB")
    print(f"Dense CNN latency: {latency:.4f} ms")

    results.append({
        "model": model_name,
        "weight_sparsity": sparsity,
        "dense_size_mb": dense_size,
        "sparse_size_mb": sparse_size,
        "dense_latency_ms": latency
    })


# Save comparison results
csv_path = "lab07/results/size_latency_results.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)


print("\n========== FINAL COMPARISON ==========")

for row in results:
    print(
        f"{row['model']}: "
        f"Dense size={row['dense_size_mb']:.2f} MB, "
        f"Sparse size={row['sparse_size_mb']:.2f} MB, "
        f"Latency={row['dense_latency_ms']:.4f} ms"
    )

print("\nResults saved:", csv_path)
