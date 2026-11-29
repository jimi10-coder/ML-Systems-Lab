
import os
import time
import yaml
import copy
import threading
import psutil
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import matplotlib.pyplot as plt

from models import CNN
from data_loader import create_dataloaders


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return 100 * correct / total


def run_experiment(base_config, batch_size, device):
    config = copy.deepcopy(base_config)
    config["data"]["batch_size"] = batch_size

    torch.manual_seed(config["experiment"]["seed"])

    train_loader, _, test_loader = create_dataloaders(config)

    model = CNN().to(device)
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"]
    )

    epochs = config["training"]["epochs"]

    # Monitor peak RAM usage in the current Python process.
    process = psutil.Process(os.getpid())
    peak_memory = [process.memory_info().rss / (1024 ** 2)]
    monitoring = [True]

    def monitor_memory():
        while monitoring[0]:
            current_memory = process.memory_info().rss / (1024 ** 2)
            peak_memory[0] = max(peak_memory[0], current_memory)
            time.sleep(0.01)

    monitor_thread = threading.Thread(target=monitor_memory)
    monitor_thread.start()

    total_images = 0
    model.train()

    start_time = time.perf_counter()

    try:
        for epoch in range(epochs):
            model.train()
            running_loss = 0.0

            for images, labels in train_loader:
                images = images.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                outputs = model(images)
                loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                total_images += labels.size(0)

            average_loss = running_loss / len(train_loader)

            print(
                f"Batch {batch_size} | "
                f"Epoch {epoch + 1}/{epochs} | "
                f"Loss: {average_loss:.4f}"
            )

    finally:
        monitoring[0] = False
        monitor_thread.join()

    training_time = time.perf_counter() - start_time

    throughput = total_images / training_time

    test_accuracy = evaluate(model, test_loader, device)

    return {
        "batch_size": batch_size,
        "training_time_seconds": training_time,
        "throughput_samples_per_second": throughput,
        "peak_memory_mb": peak_memory[0],
        "test_accuracy_percent": test_accuracy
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
    print("Epochs per experiment:", config["training"]["epochs"])

    batch_sizes = [32, 64, 128, 256, 512]
    results = []

    for batch_size in batch_sizes:
        print(f"\n--- Testing batch size {batch_size} ---")

        result = run_experiment(config, batch_size, device)
        results.append(result)

        print(
            f"Test accuracy: {result['test_accuracy_percent']:.2f}%"
        )
        print(
            f"Throughput: "
            f"{result['throughput_samples_per_second']:.2f} images/s"
        )
        print(
            f"Peak RAM: {result['peak_memory_mb']:.2f} MB"
        )

    results_dir = os.path.join(
        os.path.dirname(__file__), "..", "results"
    )
    os.makedirs(results_dir, exist_ok=True)

    dataframe = pd.DataFrame(results)

    csv_path = os.path.join(
        results_dir, "batch_comparison.csv"
    )
    dataframe.to_csv(csv_path, index=False)

    # Plot throughput
    plt.figure(figsize=(8, 5))
    plt.plot(
        dataframe["batch_size"],
        dataframe["throughput_samples_per_second"],
        marker="o"
    )
    plt.xlabel("Batch Size")
    plt.ylabel("Throughput (images/second)")
    plt.title("Batch Size vs Training Throughput")
    plt.grid(True)
    plt.savefig(
        os.path.join(results_dir, "batch_throughput.png"),
        dpi=150
    )
    plt.close()

    # Plot peak RAM
    plt.figure(figsize=(8, 5))
    plt.plot(
        dataframe["batch_size"],
        dataframe["peak_memory_mb"],
        marker="o"
    )
    plt.xlabel("Batch Size")
    plt.ylabel("Peak Process RAM (MB)")
    plt.title("Batch Size vs Peak RAM")
    plt.grid(True)
    plt.savefig(
        os.path.join(results_dir, "batch_memory.png"),
        dpi=150
    )
    plt.close()

    # Plot test accuracy
    plt.figure(figsize=(8, 5))
    plt.plot(
        dataframe["batch_size"],
        dataframe["test_accuracy_percent"],
        marker="o"
    )
    plt.xlabel("Batch Size")
    plt.ylabel("Test Accuracy (%)")
    plt.title("Batch Size vs Test Accuracy")
    plt.grid(True)
    plt.savefig(
        os.path.join(results_dir, "batch_accuracy.png"),
        dpi=150
    )
    plt.close()

    print("\n--- Final Batch Comparison ---")
    print(dataframe.to_string(index=False))

    print("\nResults saved in lab06/results/")


if __name__ == "__main__":
    main()
