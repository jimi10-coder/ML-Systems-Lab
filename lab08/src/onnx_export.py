
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from lab07.src.models import OversizedCNN


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DEVICE = torch.device("cpu")

CHECKPOINT_PATH = (
    ROOT_DIR / "lab07" / "checkpoints" / "baseline_cnn.pth"
)

RESULTS_DIR = ROOT_DIR / "lab08" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ONNX_PATH = RESULTS_DIR / "baseline_cnn.onnx"

WARMUP_RUNS = 50
TIMED_RUNS = 300

print("PyTorch version:", torch.__version__)
print("ONNX version:", onnx.__version__)
print("ONNX Runtime version:", ort.__version__)


# --------------------------------------------------
# 2. Load the trained PyTorch model
# --------------------------------------------------

print("\nLoading baseline CNN...")

model = OversizedCNN().to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True
)

if "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
else:
    state_dict = checkpoint

model.load_state_dict(state_dict)
model.eval()

print("Baseline model loaded successfully.")


# --------------------------------------------------
# 3. Create example input
# --------------------------------------------------

example_input = torch.randn(1, 1, 28, 28)

print("\nInput shape:", tuple(example_input.shape))


# --------------------------------------------------
# 4. Export the model to ONNX
# --------------------------------------------------

print("\nExporting model to ONNX...")

torch.onnx.export(
    model,
    example_input,
    str(ONNX_PATH),
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={
        "input": {0: "batch_size"},
        "output": {0: "batch_size"}
    }
)

print("ONNX model exported successfully.")
print("ONNX file:", ONNX_PATH)


# --------------------------------------------------
# 5. Check ONNX model
# --------------------------------------------------

print("\nChecking ONNX model...")

onnx_model = onnx.load(str(ONNX_PATH))
onnx.checker.check_model(onnx_model)

print("ONNX model check passed.")


# --------------------------------------------------
# 6. Compare PyTorch and ONNX outputs
# --------------------------------------------------

print("\nComparing PyTorch and ONNX outputs...")

session = ort.InferenceSession(
    str(ONNX_PATH),
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

with torch.inference_mode():
    pytorch_output = model(example_input).cpu().numpy()

onnx_output = session.run(
    None,
    {input_name: example_input.numpy()}
)[0]

absolute_difference = np.abs(
    pytorch_output - onnx_output
)

max_absolute_error = float(np.max(absolute_difference))
mean_absolute_error = float(np.mean(absolute_difference))

print(f"Maximum absolute error: {max_absolute_error:.10f}")
print(f"Mean absolute error:    {mean_absolute_error:.10f}")

TOLERANCE = 1e-4

if max_absolute_error <= TOLERANCE:
    print("PASS: ONNX outputs match PyTorch within tolerance.")
else:
    print("FAIL: ONNX outputs exceed the required tolerance.")


# --------------------------------------------------
# 7. Measure ONNX Runtime latency
# --------------------------------------------------

print("\nMeasuring ONNX Runtime latency...")

test_input = np.random.randn(
    1, 1, 28, 28
).astype(np.float32)

# Warm-up
for _ in range(WARMUP_RUNS):
    session.run(None, {input_name: test_input})

# Timed runs
start_time = time.perf_counter()

for _ in range(TIMED_RUNS):
    session.run(None, {input_name: test_input})

end_time = time.perf_counter()

onnx_latency = (
    (end_time - start_time) / TIMED_RUNS
) * 1000

print(f"ONNX Runtime latency: {onnx_latency:.4f} ms")


# --------------------------------------------------
# 8. Measure ONNX file size
# --------------------------------------------------

onnx_size = ONNX_PATH.stat().st_size / (1024 * 1024)

print(f"ONNX model size: {onnx_size:.4f} MB")


# --------------------------------------------------
# 9. Save results
# --------------------------------------------------

results = {
    "ONNX Version": onnx.__version__,
    "ONNX Runtime Version": ort.__version__,
    "Maximum Absolute Error": max_absolute_error,
    "Mean Absolute Error": mean_absolute_error,
    "Tolerance": TOLERANCE,
    "Validation Passed": max_absolute_error <= TOLERANCE,
    "ONNX Latency (ms)": onnx_latency,
    "ONNX Size (MB)": onnx_size
}

import json

json_path = RESULTS_DIR / "onnx_results.json"

with open(json_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

print("\nResults saved to:", json_path)
print("\nONNX export and validation completed!")
