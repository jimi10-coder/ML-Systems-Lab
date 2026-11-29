
import os
import sys
import csv
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models import OversizedCNN, StudentCNN, count_parameters


# Configuration
SEED = 42
EPOCHS = 10
BATCH_SIZE = 128
LEARNING_RATE = 0.001
TEMPERATURE = 4.0
ALPHA = 0.5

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
    train_dataset, batch_size=BATCH_SIZE,
    shuffle=True, num_workers=0
)

test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE,
    shuffle=False, num_workers=0
)


# Load pretrained teacher
teacher = OversizedCNN().to(DEVICE)

teacher.load_state_dict(
    torch.load(
        "lab07/checkpoints/baseline_cnn.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

teacher.eval()

for parameter in teacher.parameters():
    parameter.requires_grad = False


# Evaluate a model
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


# Train student
def train_student(use_distillation):
    student = StudentCNN().to(DEVICE)

    optimizer = torch.optim.Adam(
        student.parameters(), lr=LEARNING_RATE
    )

    ce_loss = nn.CrossEntropyLoss()
    kl_loss = nn.KLDivLoss(reduction="batchmean")

    print("\n===================================")
    if use_distillation:
        print("STUDENT WITH KNOWLEDGE DISTILLATION")
    else:
        print("STUDENT WITHOUT DISTILLATION")
    print("===================================")

    for epoch in range(EPOCHS):
        student.train()
        total_loss = 0.0

        for images, labels in train_loader:
            optimizer.zero_grad()

            student_outputs = student(images)
            classification_loss = ce_loss(student_outputs, labels)

            if use_distillation:
                with torch.no_grad():
                    teacher_outputs = teacher(images)

                student_log_probs = F.log_softmax(
                    student_outputs / TEMPERATURE, dim=1
                )

                teacher_probs = F.softmax(
                    teacher_outputs / TEMPERATURE, dim=1
                )

                distillation_loss = kl_loss(
                    student_log_probs,
                    teacher_probs
                ) * (TEMPERATURE ** 2)

                loss = (
                    ALPHA * classification_loss
                    + (1 - ALPHA) * distillation_loss
                )
            else:
                loss = classification_loss

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        accuracy = evaluate(student)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {total_loss / len(train_loader):.4f} | "
            f"Test accuracy: {accuracy:.2f}%"
        )

    return student


# Train both students
results = []

for use_distillation in [False, True]:
    student = train_student(use_distillation)

    model_name = (
        "student_distilled" if use_distillation
        else "student_normal"
    )

    checkpoint_path = (
        f"lab07/checkpoints/{model_name}.pth"
    )

    torch.save(student.state_dict(), checkpoint_path)

    # Measure model size
    model_size = os.path.getsize(checkpoint_path) / (1024 * 1024)

    # Measure inference latency
    student.eval()
    sample = torch.randn(1, 1, 28, 28)

    with torch.no_grad():
        for _ in range(20):
            student(sample)

        repetitions = 200
        start = time.perf_counter()

        for _ in range(repetitions):
            student(sample)

        latency = (
            time.perf_counter() - start
        ) / repetitions * 1000

    accuracy = evaluate(student)

    results.append({
        "model": model_name,
        "parameters": count_parameters(student),
        "accuracy": accuracy,
        "size_mb": model_size,
        "latency_ms": latency
    })

    print(f"\n{model_name} final accuracy: {accuracy:.2f}%")
    print(f"Model size: {model_size:.2f} MB")
    print(f"Inference latency: {latency:.4f} ms")


# Save comparison
os.makedirs("lab07/results", exist_ok=True)

with open(
    "lab07/results/distillation_results.csv",
    "w",
    newline=""
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)


print("\n========== DISTILLATION COMPARISON ==========")

for result in results:
    print(result)

print("\nResults saved: lab07/results/distillation_results.csv")
