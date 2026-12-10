# Task 4 – CPU Thread Scaling

## Objective
The objective was to measure how the number of CPU threads affects the inference speed of the Fashion-MNIST CNN model.

## Configuration
- Model: OversizedCNN
- Dataset: Fashion-MNIST
- Device: CPU
- Batch size: 1
- Warm-up runs: 10
- Measurement repetitions: 100
- Thread counts: 1, 2, 4, 8, 10

## Results

| CPU threads | Average latency (ms) | Measured speedup |
|---:|---:|---:|
| 1 | 2.1503 | 1.00× |
| 2 | 1.3726 | 1.57× |
| 4 | 1.4133 | 1.52× |
| 8 | 1.3172 | 1.63× |
| 10 | 1.0521 | 2.04× |

## Analysis

The best result was achieved with 10 CPU threads. The average latency decreased from 2.1503 ms with one thread to 1.0521 ms with ten threads.

However, the speedup was not linear. For example, four threads were slightly slower than two threads. This shows that adding more threads does not always improve performance proportionally.

## Conclusion

Using more CPU threads improved inference performance overall. Ten threads provided the best result in this experiment, with approximately 2.04× speedup compared with one thread.

The measured speedup was lower than the ideal linear speedup because parallel execution has overhead and the workload does not scale perfectly across threads.