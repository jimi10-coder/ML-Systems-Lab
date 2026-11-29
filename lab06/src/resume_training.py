
import os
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

            total_loss += loss.item() * labels.size(0)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return 100 * correct / total, total_loss / total


def save_checkpoint(path, epoch, model, optimizer, history):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": history,
        "torch_rng_state": torch.get_rng_state()
    }

    torch.save(checkpoint, path)
    print(f"Checkpoint saved after epoch {epoch}.")


def load_checkpoint(path, model, optimizer, device):
    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    torch.set_rng_state(checkpoint["torch_rng_state"])

    history = checkpoint["history"]
    start_epoch = checkpoint["epoch"]

    print(f"Resuming from epoch {start_epoch + 1}.")

    return start_epoch, history


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        total_samples += labels.size(0)

    return running_loss / total_samples


def main():
    config_path = os.path.join(
        os.path.dirname(__file__), "..", "configs", "config.yaml"
    )

    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    seed = config["experiment"]["seed"]
    torch.manual_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    train_loader, val_loader, test_loader = create_dataloaders(config)

    model = CNN().to(device)
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"]
    )

    total_epochs = 5
    interrupt_after_epoch = 3

    checkpoint_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "checkpoints",
        "resume_checkpoint.pth"
    )

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    history = {
        "epoch": [],
        "training_loss": [],
        "validation_accuracy": [],
        "validation_loss": []
    }

    print("Starting training...")

    # Phase 1: Train until the simulated interruption.
    for epoch in range(interrupt_after_epoch):
        # Use a reproducible shuffle order for each epoch.
        torch.manual_seed(seed + epoch)

        training_loss = train_epoch(
            model, train_loader, criterion, optimizer, device
        )

        validation_accuracy, validation_loss = evaluate(
            model, val_loader, criterion, device
        )

        history["epoch"].append(epoch + 1)
        history["training_loss"].append(training_loss)
        history["validation_accuracy"].append(validation_accuracy)
        history["validation_loss"].append(validation_loss)

        print(
            f"Epoch {epoch + 1}/{total_epochs} | "
            f"Training loss: {training_loss:.4f} | "
            f"Validation accuracy: {validation_accuracy:.2f}%"
        )

        save_checkpoint(
            checkpoint_path,
            epoch + 1,
            model,
            optimizer,
            history
        )

    print("\n--- Simulating interruption after epoch 3 ---")
    print("Training stopped. Checkpoint is available.")

    # Phase 2: Load the checkpoint and continue training.
    print("\n--- Resuming training ---")

    start_epoch, history = load_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        device
    )

    for epoch in range(start_epoch, total_epochs):
        torch.manual_seed(seed + epoch)

        training_loss = train_epoch(
            model, train_loader, criterion, optimizer, device
        )

        validation_accuracy, validation_loss = evaluate(
            model, val_loader, criterion, device
        )

        history["epoch"].append(epoch + 1)
        history["training_loss"].append(training_loss)
        history["validation_accuracy"].append(validation_accuracy)
        history["validation_loss"].append(validation_loss)

        print(
            f"Epoch {epoch + 1}/{total_epochs} | "
            f"Training loss: {training_loss:.4f} | "
            f"Validation accuracy: {validation_accuracy:.2f}%"
        )

        save_checkpoint(
            checkpoint_path,
            epoch + 1,
            model,
            optimizer,
            history
        )

    # Evaluate the final resumed model.
    test_accuracy, test_loss = evaluate(
        model, test_loader, criterion, device
    )

    results_dir = os.path.join(
        os.path.dirname(__file__), "..", "results"
    )
    os.makedirs(results_dir, exist_ok=True)

    results_path = os.path.join(
        results_dir, "resume_training.csv"
    )

    pd.DataFrame(history).to_csv(results_path, index=False)

    print("\n--- Final Results ---")
    print(f"Completed epochs: {history['epoch']}")
    print(f"Final test accuracy: {test_accuracy:.2f}%")
    print(f"Final test loss: {test_loss:.4f}")
    print(f"Training history saved to: {results_path}")
    print(f"Final checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
