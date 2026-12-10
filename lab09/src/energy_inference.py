
import sys
from pathlib import Path

import torch
import torchvision
import torchvision.transforms as transforms
from codecarbon import EmissionsTracker

# Project paths
ROOT_DIR = Path(__file__).resolve().parents[2]
LAB07_SRC = ROOT_DIR / "lab07" / "src"
CHECKPOINT_PATH = ROOT_DIR / "lab07" / "checkpoints" / "baseline_cnn.pth"
RESULTS_DIR = ROOT_DIR / "lab09" / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
sys.path.append(str(LAB07_SRC))

from models import OversizedCNN

torch.manual_seed(42)
torch.set_num_threads(10)

# Load one Fashion-MNIST test sample
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])

test_dataset = torchvision.datasets.FashionMNIST(
    root=str(ROOT_DIR / "data"),
    train=False,
    download=True,
    transform=transform
)

sample, _ = test_dataset[0]
sample = sample.unsqueeze(0)

# Load trained model
model = OversizedCNN()
model.load_state_dict(
    torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
)
model.eval()

print("Model loaded successfully.")
print("Starting inference energy measurement...")

# Start tracking only the inference workload
tracker = EmissionsTracker(
    project_name="lab09_inference",
    output_dir=str(RESULTS_DIR),
    output_file="task6_inference_emissions.csv",
    log_level="error"
)

tracker.start()

with torch.inference_mode():
    for _ in range(100):
        output = model(sample)

emissions = tracker.stop()

print("\nINFERENCE ENERGY RESULTS")
print("------------------------")
print(f"Estimated CO2 emissions: {emissions:.8f} kg CO2eq")
print("Measurement saved in lab09/results/")
