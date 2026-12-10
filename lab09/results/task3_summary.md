# Task 3 – Throughput vs. Batch Size

## Objective
The objective was to measure how batch size affects the throughput of the Fashion-MNIST CNN model.

## Configuration
- Model: OversizedCNN
- Dataset: Fashion-MNIST
- Device: CPU
- Batch sizes: 1, 2, 4, 8, 16, 32, 64, 128
- Warm-up runs: 10
- Measurement repetitions: 100

## Results

| Batch size | Throughput (samples/second) |
|---:|---:|
| 1 | 902.21 |
| 2 | 1077.68 |
| 4 | 1540.14 |
| 8 | 1833.55 |
| 16 | 1995.71 |
| 32 | 2140.93 |
| 64 | 2165.92 |
| 128 | 1828.94 |

## Analysis

Throughput increased as the batch size grew from 1 to 64. The highest throughput was 2165.92 samples per second at batch size 64.

However, throughput decreased to 1828.94 samples per second at batch size 128. This suggests that increasing the batch size does not always improve performance.

## Conclusion

Batch size 64 provided the highest throughput in this experiment. It was the best-performing batch size among the tested values.

The results show that batch size should be selected based on the model and hardware instead of always choosing the largest value.