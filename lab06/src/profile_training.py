
import os
import time
import yaml
import torch
import torch.nn as nn
import torch.optim as optim

from torch.profiler import profile, ProfilerActivity
from models import CNN
from data_loader import create_dataloaders


def main():
    config_path = os.path.join(
        os.path.dirname(__file__), "..", "configs", "config.yaml"
    )

    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    torch.manual_seed(config["experiment"]["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_loader, _, _ = create_dataloaders(config)

    model = CNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"]
    )

    model.train()
    data_iterator = iter(train_loader)
    batch_count = 0

    times = {
        "data_loading": 0.0,
        "forward_pass": 0.0,
        "backward_pass": 0.0,
        "optimizer_step": 0.0
    }

    print("\nProfiling one training epoch...")

    # Profile only the first batch to limit memory usage.
    with profile(
        activities=[ProfilerActivity.CPU],
        record_shapes=False,
        profile_memory=False,
        with_stack=False
    ) as prof:

        start = time.perf_counter()
        images, labels = next(data_iterator)
        images = images.to(device)
        labels = labels.to(device)
        times["data_loading"] += time.perf_counter() - start
        batch_count += 1

        start = time.perf_counter()
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        times["forward_pass"] += time.perf_counter() - start

        start = time.perf_counter()
        loss.backward()
        times["backward_pass"] += time.perf_counter() - start

        start = time.perf_counter()
        optimizer.step()
        times["optimizer_step"] += time.perf_counter() - start

    # Process all remaining batches without profiler overhead.
    while True:
        start = time.perf_counter()

        try:
            images, labels = next(data_iterator)
        except StopIteration:
            break

        images = images.to(device)
        labels = labels.to(device)
        times["data_loading"] += time.perf_counter() - start
        batch_count += 1

        start = time.perf_counter()
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        times["forward_pass"] += time.perf_counter() - start

        start = time.perf_counter()
        loss.backward()
        times["backward_pass"] += time.perf_counter() - start

        start = time.perf_counter()
        optimizer.step()
        times["optimizer_step"] += time.perf_counter() - start

    total_time = sum(times.values())

    print("\nBatches processed:", batch_count)
    print("Expected batches:", len(train_loader))

    if batch_count != len(train_loader):
        print("WARNING: The number of processed batches is incorrect.")

    print("\n--- Task 2: One-Epoch Timing Results ---")
    print(f"{'Operation':<20} {'Time (ms)':>12} {'Share (%)':>12}")

    for name, elapsed in times.items():
        time_ms = elapsed * 1000
        percentage = elapsed / total_time * 100 if total_time else 0
        print(f"{name:<20} {time_ms:>12.2f} {percentage:>11.2f}%")

    print(f"\nTotal measured time: {total_time * 1000:.2f} ms")

    # Display the limited first-batch profiler summary.
    print("\n--- PyTorch Profiler: First Batch ---")
    print(prof.key_averages().table(
        sort_by="self_cpu_time_total",
        row_limit=10
    ))

    results_dir = os.path.join(
        os.path.dirname(__file__), "..", "results"
    )
    os.makedirs(results_dir, exist_ok=True)

    results_path = os.path.join(
        results_dir, "profiling_results.txt"
    )

    with open(results_path, "w") as file:
        file.write("Task 2: One-Epoch Training Profile\n\n")
        file.write(f"Batches processed: {batch_count}\n")
        file.write(f"Expected batches: {len(train_loader)}\n\n")

        for name, elapsed in times.items():
            time_ms = elapsed * 1000
            percentage = elapsed / total_time * 100 if total_time else 0
            file.write(
                f"{name}: {time_ms:.2f} ms ({percentage:.2f}%)\n"
            )

        file.write(f"\nTotal measured time: {total_time * 1000:.2f} ms\n")
        file.write("\nPyTorch profiler was applied to the first batch.\n")

    print("\nResults saved to:", results_path)


if __name__ == "__main__":
    main()
