# Task 7 – PyTorch vs ONNX Runtime Comparison

## Objective
Compare the inference performance of PyTorch and ONNX Runtime using the same trained Fashion-MNIST CNN model.

## Experimental Setup
- Model: OversizedCNN
- Checkpoint: `baseline_cnn.pth`
- ONNX model: `baseline_cnn.onnx`
- Device: CPU
- Input: One normalized Fashion-MNIST image (1 × 1 × 28 × 28)
- Warm-up runs: 10
- Timed runs: 100
- Batch size: 1

## Results

| Metric | PyTorch | ONNX Runtime |
|---|---:|---:|
| p50 latency (ms) | 1.0368 | 0.2931 |
| p95 latency (ms) | 5.3751 | 0.3658 |
| p99 latency (ms) | 16.9287 | 0.4934 |
| Mean latency (ms) | 1.8837 | 0.3101 |
| Throughput (samples/s) | 530.88 | 3224.95 |

## Output Validation
The maximum absolute difference between PyTorch and ONNX outputs was 0.0000028610. This is below the tolerance of 0.0001, so output validation passed.

## Conclusion
ONNX Runtime achieved lower latency and higher throughput than PyTorch in this experiment. Its average throughput was approximately 6.1 times higher.

PyTorch also showed larger differences between median and tail latency, which suggests occasional latency spikes.

The results show that ONNX Runtime can provide faster CPU inference for this model. However, the experiment used one image and a limited number of measurements, so further testing with more inputs and repeated benchmark sessions would improve confidence in the results.