# Task 4 — ONNX Export and Runtime Validation

## Objective
Export the trained baseline CNN to ONNX and verify that its outputs match the original PyTorch model.

## Configuration
- Model: OversizedCNN
- Framework: PyTorch
- ONNX version: 1.23.2
- ONNX Runtime version: 1.32.0
- Execution provider: CPUExecutionProvider
- Input shape: (1, 1, 28, 28)

## Validation Results

| Measurement | Result |
|---|---:|
| Maximum absolute error | 0.0000021458 |
| Mean absolute error | 0.0000009127 |
| Required tolerance | 0.0001 |
| Validation | PASS |

The maximum absolute error is below the required tolerance of 0.0001. Therefore, the ONNX model produces outputs that closely match the original PyTorch model.

## Performance Results

| Measurement | Result |
|---|---:|
| ONNX Runtime latency | 0.5458 ms |
| ONNX model size | 0.0038 MB |

## Conclusion

The baseline CNN was successfully exported to ONNX. The ONNX model passed the model checker and numerical comparison test.

This experiment demonstrates that the model can be exported to a deployment format while maintaining numerical agreement with the original PyTorch model. ONNX Runtime also provides a way to evaluate inference performance outside the original PyTorch environment.