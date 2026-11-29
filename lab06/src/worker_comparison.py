
import os
import time
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import matplotlib.pyplot as plt

from models import CNN
from data_loader import create_dataloaders


def run_experiment(config, num_workers, device):
    # Set the worker count for this experiment
    config["data"]["num_workers"] = num_workers

    # Create data loaders
    train_loader, _, _ = create_dataloaders(config)

    # Create a fresh model for each experiment
    torch.manual_seed(config["experiment"]["seed"])
    model = CNN().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"]
    )

    model.train()

    # Measure one complete training epoch
    start_time = time.perf_counter()

    total_images = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_images += labels.size(0)

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed_time = time.perf_counter() - start_time

    throughput = total_images / elapsed_time

    print(
        f"Workers: {num_workers} | "
        f"Time: {elapsed_time:.2f} seconds | "
        f"Throughput: {throughput:.2f} images/second"
    )

    return {
        "num_workers": num_workers,
        "time_seconds": elapsed_time,
        "throughput_samples_per_second": throughput
    }


def main():
    config_path = os.path.join(
        os.path.dirname(__file__), "..", "configs", "config.yaml"
    )

    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)
    print("\nStarting worker comparison...\n")

    worker_values = [0, 1, 2, 4, 8]
    results = []

    for workers in worker_values:
        result = run_experiment(config, workers, device)
        results.append(result)

    # Save results as CSV
    results_dir = os.path.join(
        os.path.dirname(__file__), "..", "results"
    )
    os.makedirs(results_dir, exist_ok=True)

    dataframe = pd.DataFrame(results)

    csv_path = os.path.join(
        results_dir, "worker_comparison.csv"
    )
    dataframe.to_csv(csv_path, index=False)

    # Create throughput plot
    plt.figure(figsize=(8, 5))
    plt.plot(
        dataframe["num_workers"],
        dataframe["throughput_samples_per_second"],
        marker="o"
    )

    plt.xlabel("Number of Workers")
    plt.ylabel("Throughput (images/second)")
    plt.title("DataLoader Worker Comparison")
    plt.xticks(worker_values)
    plt.grid(True)

    plot_path = os.path.join(
        results_dir, "worker_comparison.png"
    )
    plt.savefig(plot_path, dpi=150)
    plt.close()

    best_row = dataframe.loc[
        dataframe["throughput_samples_per_second"].idxmax()
    ]

    print("\n--- Worker Comparison Results ---")
    print(dataframe.to_string(index=False))

    print(
        f"\nBest worker count: {int(best_row['num_workers'])}"
    )
    print(
        f"Best throughput: "
        f"{best_row['throughput_samples_per_second']:.2f} images/second"
    )

    print("\nCSV saved to:", csv_path)
    print("Plot saved to:", plot_path)


if __name__ == "__main__":
    main()
