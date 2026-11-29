
import os
import copy
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd

from models import CNN
from data_loader import create_dataloaders


def set_seed(seed):
    torch.manual_seed(seed)


def evaluate(model, loader, criterion, device):
    model.eval()
    correct = 0
    total = 0
    total_loss = 0.0

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return 100 * correct / total, total_loss / total


def train_experiment(config, batch_size, accumulation_steps, device):
    set_seed(config["experiment"]["seed"])

    experiment_config = copy.deepcopy(config)
    experiment_config["data"]["batch_size"] = batch_size

    train_loader, val_loader, test_loader = create_dataloaders(
        experiment_config
    )

    model = CNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"]
    )

    epochs = 5

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        total_samples = 0

        optimizer.zero_grad()

        for batch_index, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)

            if accumulation_steps == 1:
                outputs = model(images)
                loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

            else:
                # Find the number of samples in this accumulation group.
                group_start = (
                    batch_index // accumulation_steps
                ) * accumulation_steps

                group_samples = min(
                    accumulation_steps * batch_size,
                    len(train_loader.dataset) - group_start * batch_size
                )

                outputs = model(images)

                # Sum the losses so we can average gradients
                # correctly across all samples in the group.
                summed_loss = nn.functional.cross_entropy(
                    outputs,
                    labels,
                    reduction="sum"
                )

                summed_loss.backward()

                is_last_batch = (
                    batch_index + 1 == len(train_loader)
                )
                is_group_end = (
                    (batch_index + 1) % accumulation_steps == 0
                )

                if is_group_end or is_last_batch:
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.div_(group_samples)

                    optimizer.step()
                    optimizer.zero_grad()

                loss = summed_loss / labels.size(0)

            running_loss += loss.item() * labels.size(0)
            total_samples += labels.size(0)

        average_loss = running_loss / total_samples

        val_accuracy, val_loss = evaluate(
            model, val_loader, criterion, device
        )

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Training loss: {average_loss:.4f} | "
            f"Validation accuracy: {val_accuracy:.2f}%"
        )

    test_accuracy, test_loss = evaluate(
        model, test_loader, criterion, device
    )

    return {
        "batch_size": batch_size,
        "accumulation_steps": accumulation_steps,
        "effective_batch_size": batch_size * accumulation_steps,
        "test_accuracy": test_accuracy,
        "test_loss": test_loss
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
    print("\nExperiment 1: Normal batch size 256")

    normal_result = train_experiment(
        config,
        batch_size=256,
        accumulation_steps=1,
        device=device
    )

    print("\nExperiment 2: Batch size 64, accumulation steps 4")

    accumulation_result = train_experiment(
        config,
        batch_size=64,
        accumulation_steps=4,
        device=device
    )

    results = pd.DataFrame([
        normal_result,
        accumulation_result
    ])

    results_dir = os.path.join(
        os.path.dirname(__file__), "..", "results"
    )
    os.makedirs(results_dir, exist_ok=True)

    output_path = os.path.join(
        results_dir, "gradient_accumulation.csv"
    )

    results.to_csv(output_path, index=False)

    print("\n--- Gradient Accumulation Comparison ---")
    print(results.to_string(index=False))
    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
