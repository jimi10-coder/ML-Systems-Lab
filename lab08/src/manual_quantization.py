
import torch
import torch.nn as nn
import csv
import os

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHECKPOINT_PATH = os.path.join(
    BASE_DIR, "lab07", "checkpoints", "baseline_cnn.pth"
)
RESULTS_DIR = os.path.join(BASE_DIR, "lab08", "results")

os.makedirs(RESULTS_DIR, exist_ok=True)


def quantize_tensor(weights, bits, per_channel=False):
    """
    Quantize a tensor using symmetric quantization.
    Zero-point is always 0.
    """

    qmax = 2 ** (bits - 1) - 1
    qmin = -qmax

    if per_channel:
        # Calculate one scale for each output channel.
        max_values = weights.abs().amax(dim=(1, 2, 3), keepdim=True)
    else:
        # Calculate one scale for the complete tensor.
        max_values = weights.abs().max()

    scale = max_values / qmax
    scale = torch.clamp(scale, min=1e-8)

    # Quantize the weights.
    quantized = torch.round(weights / scale)
    quantized = torch.clamp(quantized, qmin, qmax)

    # Reconstruct the weights.
    reconstructed = quantized * scale

    # Calculate mean squared error.
    mse = torch.mean((weights - reconstructed) ** 2).item()

    return quantized, reconstructed, mse


def main():
    print("Loading baseline CNN checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    # Select the first convolution layer's weights.
    weights = checkpoint["features.0.weight"].float()

    print("Selected weight tensor:", tuple(weights.shape))
    print("\nStarting manual quantization...\n")

    results = []

    for bits in [8, 4, 2]:
        for method in ["per-tensor", "per-channel"]:

            per_channel = method == "per-channel"

            quantized, reconstructed, mse = quantize_tensor(
                weights,
                bits,
                per_channel
            )

            results.append({
                "bits": bits,
                "method": method,
                "mse": mse
            })

            print(
                f"{bits}-bit | {method:12s} | "
                f"MSE: {mse:.8f}"
            )

    # Save results to CSV.
    csv_path = os.path.join(RESULTS_DIR, "manual_quantization_results.csv")

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["bits", "method", "mse"]
        )
        writer.writeheader()
        writer.writerows(results)

    print("\nResults saved to:", csv_path)
    print("\nManual quantization completed!")


if __name__ == "__main__":
    main()

