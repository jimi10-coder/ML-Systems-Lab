
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def create_dataloaders(config):
    # Read settings from YAML configuration
    data_config = config["data"]
    seed = config["experiment"]["seed"]

    batch_size = data_config["batch_size"]
    num_workers = data_config["num_workers"]
    data_root = data_config["root"]

    # Image transformations (same as Lab 3)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))
    ])

    # Download and load training dataset
    full_train_dataset = datasets.FashionMNIST(
        root=data_root,
        train=True,
        download=True,
        transform=transform
    )

    # Split into training and validation datasets
    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [55000, 5000],
        generator=torch.Generator().manual_seed(seed)
    )

    # Load test dataset
    test_dataset = datasets.FashionMNIST(
        root=data_root,
        train=False,
        download=True,
        transform=transform
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, val_loader, test_loader
