# Task 2 – Single-Sample Latency Benchmark

## Objective
Measure the inference latency of the Fashion-MNIST CNN for a single input image.

## Experimental Setup
- Model: OversizedCNN
- Device: CPU
- Batch size: 1
- Warm-up runs: 10
- Timed runs: 100

## Results

| Metric | Result |
|---|---:|
| Cold-start latency | 110.0631 ms |
| p50 latency | 0.9546 ms |
| p95 latency | 1.5525 ms |
| p99 latency | 1.7311 ms |
| Mean latency | 1.1339 ms |
| Throughput | 881.95 samples/s |

## Conclusion
The model achieved a median inference latency of approximately 0.95 ms. The cold-start latency was much higher because it included the initial loading and execution overhead.

The results show that measuring warm inference separately from cold-start latency gives a clearer picture of normal model performance.