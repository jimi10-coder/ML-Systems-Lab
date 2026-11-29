
import os
import random
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import mlflow
import mlflow.pytorch

from models import CNN
from data_loader import create_dataloaders


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)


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


def train():
    # Load YAML configuration
    config_path = os.path.join(
        os.path.dirname(__file__), "..", "configs", "config.yaml"
    )

    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    # Reproducibility
    seed = config["experiment"]["seed"]
    set_seed(seed)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Data
    train_loader, val_loader, test_loader = create_dataloaders(config)

    # Model
    model = CNN().to(device)
    criterion = nn.CrossEntropyLoss()

    # Optimizer
    optimizer_name = config["training"]["optimizer"].lower()
    learning_rate = config["training"]["learning_rate"]

    if optimizer_name == "adam":
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    elif optimizer_name == "sgd":
        optimizer = optim.SGD(
            model.parameters(), lr=learning_rate, momentum=0.9
        )
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    epochs = config["training"]["epochs"]

    # MLflow setup
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    checkpoint_path = config["checkpoint"]["save_path"]
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    best_accuracy = 0.0

    with mlflow.start_run():
        # Log experiment parameters
        mlflow.log_params({
            "model": config["model"]["name"],
            "seed": seed,
            "batch_size": config["data"]["batch_size"],
            "num_workers": config["data"]["num_workers"],
            "epochs": epochs,
            "learning_rate": learning_rate,
            "optimizer": optimizer_name
        })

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

            average_loss = running_loss / len(train_loader)
            validation_accuracy = evaluate(model, val_loader, device)

            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Loss: {average_loss:.4f} | "
                f"Validation accuracy: {validation_accuracy:.2f}%"
            )

            # Log metrics
            mlflow.log_metric("training_loss", average_loss, step=epoch + 1)
            mlflow.log_metric(
                "validation_accuracy", validation_accuracy, step=epoch + 1
            )

            # Save the best checkpoint
            if validation_accuracy > best_accuracy:
                best_accuracy = validation_accuracy

                torch.save({
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_accuracy": best_accuracy,
                    "config": config
                }, checkpoint_path)

        # Load best model before final test evaluation
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])

        test_accuracy = evaluate(model, test_loader, device)

        mlflow.log_metric("best_validation_accuracy", best_accuracy)
        mlflow.log_metric("test_accuracy", test_accuracy)

        mlflow.log_artifact(checkpoint_path)

        print("\nTraining completed!")
        print(f"Best validation accuracy: {best_accuracy:.2f}%")
        print(f"Test accuracy: {test_accuracy:.2f}%")
        print(f"Checkpoint saved: {checkpoint_path}")


if __name__ == "__main__":
    train()
