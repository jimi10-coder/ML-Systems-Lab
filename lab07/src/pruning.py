
import os
import sys
import csv
import copy

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models import OversizedCNN


# Configuration
SEED = 42
SPARSITY_LEVELS = [0, 0.25, 0.5, 0.75, 0.9, 0.95]
EPOCHS = 3
DEVICE = torch.device("cpu")

torch.manual_seed(SEED)


# Load Fashion-MNIST
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])

test_dataset = datasets.FashionMNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

train_dataset = datasets.FashionMNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

# Same 55,000 / 5,000 split as Lab 3 and Lab 6
train_dataset, _ = torch.utils.data.random_split(
    train_dataset,
    [55000, 5000],
    generator=torch.Generator().manual_seed(SEED)
)

train_loader = DataLoader(
    train_dataset, batch_size=128, shuffle=True, num_workers=0
)

test_loader = DataLoader(
    test_dataset, batch_size=128, shuffle=False, num_workers=0
)


# Model parameters to prune
def get_prunable_parameters(model):
    parameters = []

    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            parameters.append((module, "weight"))

    return parameters


# Apply global magnitude pruning
def apply_global_pruning(model, amount):
    parameters = get_prunable_parameters(model)

    if amount > 0:
        prune.global_unstructured(
            parameters,
            pruning_method=prune.L1Unstructured,
            amount=amount
        )


# Apply layer-wise magnitude pruning
def apply_layerwise_pruning(model, amount):
    if amount > 0:
        for module, name in get_prunable_parameters(model):
            prune.l1_unstructured(
                module,
                name=name,
                amount=amount
            )


# Count actual weight sparsity
def calculate_sparsity(model):
    total_weights = 0
    zero_weights = 0

    for module, _ in get_prunable_parameters(model):
        weights = module.weight.detach()
        total_weights += weights.numel()
        zero_weights += (weights == 0).sum().item()

    return zero_weights / total_weights


# Fine-tune while pruning masks remain active
def fine_tune(model):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        total_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(
            f"    Fine-tune epoch {epoch + 1}/{EPOCHS} "
            f"| Loss: {total_loss / len(train_loader):.4f}"
        )


# Evaluate model
def evaluate(model):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            total += labels.size(0)
            correct += (predictions == labels).sum().item()

    return 100 * correct / total


# Load baseline checkpoint
baseline_path = "lab07/checkpoints/baseline_cnn.pth"

baseline_state = torch.load(
    baseline_path,
    map_location=DEVICE,
    weights_only=True
)

results = []

for method in ["global", "layerwise"]:
    print(f"\n========== {method.upper()} PRUNING ==========")

    for sparsity in SPARSITY_LEVELS:
        print(f"\nTarget sparsity: {sparsity * 100:.0f}%")

        model = OversizedCNN().to(DEVICE)
        model.load_state_dict(baseline_state)

        if method == "global":
            apply_global_pruning(model, sparsity)
        else:
            apply_layerwise_pruning(model, sparsity)

        actual_sparsity = calculate_sparsity(model)
        print(f"Actual sparsity before fine-tuning: {actual_sparsity:.4f}")

        if sparsity > 0:
            fine_tune(model)

        # Remove pruning reparameterization after fine-tuning.
        # The zero weights remain zero in the saved dense model.
        for module, name in get_prunable_parameters(model):
            if hasattr(module, name + "_orig"):
                prune.remove(module, name)

        accuracy = evaluate(model)
        final_sparsity = calculate_sparsity(model)

        print(f"Test accuracy: {accuracy:.2f}%")
        print(f"Final sparsity: {final_sparsity:.4f}")

        results.append({
            "method": method,
            "target_sparsity": sparsity,
            "actual_sparsity": final_sparsity,
            "test_accuracy": accuracy
        })

        save_name = f"lab07/checkpoints/{method}_{int(sparsity * 100)}.pth"
        torch.save(model.state_dict(), save_name)


# Save results to CSV
os.makedirs("lab07/results", exist_ok=True)

csv_path = "lab07/results/pruning_results.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)


# Plot accuracy against actual sparsity
plt.figure(figsize=(9, 6))

for method in ["global", "layerwise"]:
    method_results = [
        row for row in results if row["method"] == method
    ]

    x = [row["actual_sparsity"] * 100 for row in method_results]
    y = [row["test_accuracy"] for row in method_results]

    plt.plot(x, y, marker="o", label=method.capitalize())

plt.xlabel("Actual weight sparsity (%)")
plt.ylabel("Test accuracy (%)")
plt.title("Global vs Layer-wise Magnitude Pruning")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("lab07/results/pruning_accuracy.png")
plt.show()

print("\nPruning experiments completed!")
print("Results saved:", csv_path)
