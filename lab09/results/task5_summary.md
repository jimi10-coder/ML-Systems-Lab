# Task 5 – Roofline-Style Experiment

## Objective
The objective was to compare computational performance and memory bandwidth using two CPU workloads.

## Hardware
- CPU: Intel Core i5-1235U
- Total cores: 10
- Threads: 12
- PyTorch CPU threads: 10

## Part 1: Matrix Multiplication

| Matrix size | Achieved performance |
|---:|---:|
| 128 | 38.0470 GFLOP/s |
| 256 | 21.4482 GFLOP/s |
| 512 | 82.1577 GFLOP/s |
| 1024 | 111.5152 GFLOP/s |
| 2048 | 232.2411 GFLOP/s |

The highest measured performance was 232.2411 GFLOP/s with matrix size 2048.

Performance generally increased with larger matrices. The smaller measurements were less consistent, probably because short operations are more affected by timing overhead and system activity.

## Part 2: Element-Wise Addition

- Number of elements: 10,000,000
- Average execution time: 0.007852 seconds
- Estimated memory bandwidth: 15.2820 GB/s

## Part 3: Roofline-Style Classification

**Matrix multiplication: Compute-bound**

Matrix multiplication performs many arithmetic operations for each amount of data loaded. Therefore, its performance is strongly influenced by the CPU's computational capacity.

**Element-wise addition: Memory-bound**

Element-wise addition performs little computation while reading two arrays and writing one array. Therefore, its performance is strongly influenced by memory bandwidth.

## CPU Peak Performance Limitation

The Intel Core i5-1235U supports AVX2 instructions. However, Intel does not provide one official peak CPU FLOP/s value on its specification page. Therefore, the measured 232.2411 GFLOP/s is reported as experimental performance, not as a percentage of an official peak.

## Conclusion

The experiment showed two different workload behaviours. Matrix multiplication achieved higher computational performance with larger matrices, while element-wise addition was limited mainly by data movement.

This demonstrates the difference between compute-bound and memory-bound workloads.