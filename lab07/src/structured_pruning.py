
import os
import sys
import csv

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models import OversizedCNN


# Configuration
SEED = 42
PRUNING_LEVELS = [0.10, 0.25, 0.50]
EPOCHS = 3
DEVICE = torch.device("cpu")

torch.manual_seed(SEED)


# Load Fashion-MNIST
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])

full_train = datasets.FashionMNIST(
    root="./data", train=True, download=True, transform=transform
)

train_dataset, _ = random_split(
    full_train,
    [55000, 5000],
    generator=torch.Generator().manual_seed(SEED)
)

test_dataset = datasets.FashionMNIST(
    root="./data", train=False, download=True, transform=transform
)

train_loader = DataLoader(
    train_dataset, batch_size=128, shuffle=True, num_workers=0
)

test_loader = DataLoader(
    test_dataset, batch_size=128, shuffle=False, num_workers=0
)


# Apply structured pruning to convolutional filters
def apply_structured_pruning(model, amount):
    for module in model.modules():
        if isinstance(module, nn.Conv2d) and amount > 0:
            prune.ln_structured(
                module,
                name="weight",
                amount=amount,
                n=2,
                dim=0
            )


# Count completely zeroed output filters
def count_zero_filters(model):
    total_filters = 0
    zero_filters = 0

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            weights = module.weight.detach()

            # A filter is zero if all its weights are zero
            filter_norms = torch.norm(
                weights.reshape(weights.shape[0], -1),
                p=2,
                dim=1
            )

            total_filters += filter_norms.numel()
            zero_filters += (filter_norms == 0).sum().item()

    return zero_filters, total_filters


# Fine-tune with pruning masks fixed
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


# Evaluate test accuracy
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
baseline_state = torch.load(
    "lab07/checkpoints/baseline_cnn.pth",
    map_location=DEVICE,
    weights_only=True
)

results = []

for amount in PRUNING_LEVELS:
    print(f"\n========== STRUCTURED PRUNING: {amount * 100:.0f}% ==========")

    model = OversizedCNN().to(DEVICE)
    model.load_state_dict(baseline_state)

    apply_structured_pruning(model, amount)

    zero_filters, total_filters = count_zero_filters(model)
    actual_filter_sparsity = zero_filters / total_filters

    print(f"Zeroed filters: {zero_filters}/{total_filters}")
    print(f"Actual filter sparsity: {actual_filter_sparsity:.2%}")

    fine_tune(model)

    # Remove pruning reparameterization.
    # Zeroed filters remain zero, but layer dimensions are unchanged.
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            if hasattr(module, "weight_orig"):
                prune.remove(module, "weight")

    accuracy = evaluate(model)

    zero_filters, total_filters = count_zero_filters(model)
    final_filter_sparsity = zero_filters / total_filters

    print(f"Test accuracy: {accuracy:.2f}%")
    print(f"Final filter sparsity: {final_filter_sparsity:.2%}")

    results.append({
        "target_filter_sparsity": amount,
        "actual_filter_sparsity": final_filter_sparsity,
        "test_accuracy": accuracy
    })

    checkpoint_path = (
        f"lab07/checkpoints/structured_{int(amount * 100)}.pth"
    )
    torch.save(model.state_dict(), checkpoint_path)


# Save results
os.makedirs("lab07/results", exist_ok=True)

csv_path = "lab07/results/structured_pruning_results.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)


# Plot accuracy against actual filter sparsity
x = [r["actual_filter_sparsity"] * 100 for r in results]
y = [r["test_accuracy"] for r in results]

plt.figure(figsize=(8, 5))
plt.plot(x, y, marker="o")
plt.xlabel("Actual filter sparsity (%)")
plt.ylabel("Test accuracy (%)")
plt.title("Structured Pruning: Accuracy vs Filter Sparsity")
plt.grid(True)
plt.tight_layout()
plt.savefig("lab07/results/structured_pruning_accuracy.png")
plt.show()

print("\nStructured pruning completed!")
print("Results saved:", csv_path)
