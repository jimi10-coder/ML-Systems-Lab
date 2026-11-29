
import os
import sys
import time
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models import OversizedCNN, count_parameters


# 1. Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cpu")
print("Using device:", device)


# 2. Load Fashion-MNIST
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])

full_train = datasets.FashionMNIST(
    root="./data", train=True, download=True, transform=transform
)

train_dataset, val_dataset = random_split(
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


# 3. Create model
model = OversizedCNN().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("Parameters:", count_parameters(model))


# 4. Train for 5 epochs
epochs = 5

for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    average_loss = running_loss / len(train_loader)
    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Training loss: {average_loss:.4f}"
    )


# 5. Evaluate test accuracy
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        total += labels.size(0)
        correct += (predictions == labels).sum().item()

accuracy = 100 * correct / total
print(f"\nTest accuracy: {accuracy:.2f}%")


# 6. Measure inference latency (batch size 1)
sample = torch.randn(1, 1, 28, 28).to(device)

with torch.no_grad():
    for _ in range(20):
        model(sample)

    start = time.perf_counter()

    repetitions = 200
    for _ in range(repetitions):
        model(sample)

    latency = (time.perf_counter() - start) / repetitions * 1000

print(f"Average inference latency: {latency:.4f} ms")


# 7. Save model and measure file size
checkpoint_path = "lab07/checkpoints/baseline_cnn.pth"

torch.save(model.state_dict(), checkpoint_path)

model_size = os.path.getsize(checkpoint_path) / (1024 * 1024)

print(f"Model size: {model_size:.2f} MB")


# 8. Save results
os.makedirs("lab07/results", exist_ok=True)

with open("lab07/results/baseline_results.txt", "w") as file:
    file.write("OVERSIZED CNN BASELINE RESULTS\n")
    file.write(f"Parameters: {count_parameters(model)}\n")
    file.write(f"Test accuracy: {accuracy:.2f}%\n")
    file.write(f"Model size: {model_size:.2f} MB\n")
    file.write(f"Inference latency: {latency:.4f} ms\n")

print("\nBaseline training completed!")
