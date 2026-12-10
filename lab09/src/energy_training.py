
import sys
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from codecarbon import EmissionsTracker

# Project paths
ROOT_DIR = Path(__file__).resolve().parents[2]
LAB07_SRC = ROOT_DIR / "lab07" / "src"
RESULTS_DIR = ROOT_DIR / "lab09" / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
sys.path.append(str(LAB07_SRC))

from models import OversizedCNN, count_parameters

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(10)

device = torch.device("cpu")
print("Using device:", device)

# Load Fashion-MNIST
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])

full_train = datasets.FashionMNIST(
    root=str(ROOT_DIR / "data"),
    train=True,
    download=True,
    transform=transform
)

train_dataset, val_dataset = random_split(
    full_train,
    [55000, 5000],
    generator=torch.Generator().manual_seed(SEED)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=128,
    shuffle=True,
    num_workers=0
)

# Create model and training components
model = OversizedCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("Model parameters:", count_parameters(model))
print("Training samples:", len(train_dataset))
print("Epochs: 5")
print("\nStarting CodeCarbon training measurement...")

# Start measuring immediately before training
tracker = EmissionsTracker(
    project_name="lab09_training",
    output_dir=str(RESULTS_DIR),
    output_file="task6_training_emissions.csv",
    log_level="error"
)

tracker.start()

epochs = 5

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

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Training loss: {average_loss:.4f}"
    )

# Stop measurement after the fifth epoch
emissions = tracker.stop()

print("\nTRAINING ENERGY RESULTS")
print("-----------------------")
print(f"Estimated CO2 emissions: {emissions:.8f} kg CO2eq")
print("Results saved in lab09/results/")
