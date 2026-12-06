# Task 2 – Post-Training Dynamic Quantization

## Objective
The objective was to apply dynamic quantization to the baseline CNN model and compare its accuracy, model size, and inference latency with the original model.

## Configuration
- Model: OversizedCNN
- Dataset: Fashion-MNIST
- Quantization method: Dynamic quantization
- Quantized layers: Linear layers
- Data type: INT8
- Backend: oneDNN
- Device: CPU

## Results

| Metric | Original Model | Dynamic Quantization |
|---|---:|---:|
| Accuracy | 91.79% | 91.80% |
| Latency | 0.8036 ms | 1.1191 ms |
| Model size | 4.4797 MB | 2.1824 MB |

## Analysis

Dynamic quantization reduced the model size by approximately 51.3%.

The accuracy remained almost unchanged, increasing slightly from 91.79% to 91.80%.

However, inference latency increased from 0.8036 ms to 1.1191 ms. This means that the quantized model was smaller but slower in this experiment.

Dynamic quantization was applied only to the Linear layers. The convolutional layers remained in floating-point format.

## Conclusion

Dynamic quantization successfully reduced the model size while maintaining its accuracy. However, it did not improve inference speed on the tested CPU and backend.

The results show that quantization can reduce storage requirements, but its performance benefits depend on the model architecture and hardware.