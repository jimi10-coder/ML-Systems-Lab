# Task 3 — Static Quantization

## Objective
Apply post-training static quantization to the baseline CNN and evaluate its accuracy, model size, and inference latency.

## Configuration
- Model: OversizedCNN
- Framework: PyTorch 2.15.0+cpu
- Backend: oneDNN
- Device: CPU
- Calibration dataset: 500 randomly selected Fashion-MNIST training images
- Test dataset: 10,000 Fashion-MNIST test images
- Quantization method: FX Graph Mode Static Quantization

## Results

| Metric | Original Model | Static Quantization |
|--------|----------:|---------------:|
| Accuracy | 91.79% | 91.91% |
| Latency | 0.7547 ms | 4.2867 ms |
| Model Size | 4.4797 MB | 1.1391 MB |

## Analysis

Static quantization reduced the model size by approximately 74.6%. Accuracy increased slightly from 91.79% to 91.91%.

However, inference latency increased from 0.7547 ms to 4.2867 ms. This means static quantization did not improve inference speed in this environment.

The experiment shows that quantization can significantly reduce model size without necessarily improving latency. Hardware and backend support can influence performance.

## Calibration

The model was calibrated using 500 randomly selected images from the Fashion-MNIST training dataset. Calibration helps determine quantization parameters based on activation values.

A representative calibration dataset is important because it should reflect the data the model will receive in real use. The test dataset was kept separate for evaluation.

## Conclusion

Static quantization achieved a much smaller model while maintaining similar accuracy. However, it was slower on the tested CPU environment. Therefore, model size, accuracy, latency, and hardware support should all be considered when selecting a deployment model.