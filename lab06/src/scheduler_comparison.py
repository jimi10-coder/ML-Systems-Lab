
import os
import copy
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd

from models import CNN
from data_loader import create_dataloaders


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

            total_loss += loss.item()
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = 100 * correct / total
    average_loss = total_loss / len(loader)

    return accuracy, average_loss


def create_optimizer(name, model, learning_rate):
    if name == "Adam":
        return optim.Adam(model.parameters(), lr=learning_rate)

    if name == "SGD":
        return optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=0.9
        )

    raise ValueError(f"Unknown optimizer: {name}")


def create_scheduler(name, optimizer, epochs):
    if name == "StepLR":
        return optim.lr_scheduler.StepLR(
            optimizer,
            step_size=3,
            gamma=0.5
        )

    if name == "CosineAnnealingLR":
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs
        )

    if name == "ReduceLROnPlateau":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=2
        )

    raise ValueError(f"Unknown scheduler: {name}")


def run_experiment(base_config, optimizer_name, scheduler_name, device):
    config = copy.deepcopy(base_config)

    torch.manual_seed(config["experiment"]["seed"])

    train_loader, val_loader, test_loader = create_dataloaders(config)

    model = CNN().to(device)
    criterion = nn.CrossEntropyLoss()

    learning_rate = config["training"]["learning_rate"]
    epochs = 10

    optimizer = create_optimizer(
        optimizer_name,
        model,
        learning_rate
    )

    scheduler = create_scheduler(
        scheduler_name,
        optimizer,
        epochs
    )

    print(f"\n{optimizer_name} + {scheduler_name}")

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

        average_training_loss = running_loss / len(train_loader)

        validation_accuracy, validation_loss = evaluate(
            model,
            val_loader,
            criterion,
            device
        )

        # ReduceLROnPlateau needs validation loss.
        if scheduler_name == "ReduceLROnPlateau":
            scheduler.step(validation_loss)
        else:
            scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Training loss: {average_training_loss:.4f} | "
            f"Validation accuracy: {validation_accuracy:.2f}% | "
            f"Learning rate: {current_lr:.6f}"
        )

    test_accuracy, test_loss = evaluate(
        model,
        test_loader,
        criterion,
        device
    )

    print(f"Final test accuracy: {test_accuracy:.2f}%")

    return {
        "optimizer": optimizer_name,
        "scheduler": scheduler_name,
        "epochs": epochs,
        "final_test_accuracy": test_accuracy,
        "final_test_loss": test_loss,
        "final_learning_rate": optimizer.param_groups[0]["lr"]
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
    print("Training budget: 10 epochs per experiment")

    optimizers = ["Adam", "SGD"]
    schedulers = [
        "StepLR",
        "CosineAnnealingLR",
        "ReduceLROnPlateau"
    ]

    results = []

    for optimizer_name in optimizers:
        for scheduler_name in schedulers:
            result = run_experiment(
                config,
                optimizer_name,
                scheduler_name,
                device
            )
            results.append(result)

    results_dir = os.path.join(
        os.path.dirname(__file__), "..", "results"
    )
    os.makedirs(results_dir, exist_ok=True)

    dataframe = pd.DataFrame(results)

    output_path = os.path.join(
        results_dir,
        "scheduler_comparison.csv"
    )

    dataframe.to_csv(output_path, index=False)

    print("\n--- Final Optimizer and Scheduler Comparison ---")
    print(dataframe.to_string(index=False))

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
