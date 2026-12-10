# Lab 09 – Benchmark Protocol

## 1. Objective

The objective is to measure the performance of the Fashion-MNIST CNN model under controlled conditions. The benchmark will focus on single-sample inference latency and throughput.

## 2. Workload

- Model: Fashion-MNIST CNN
- Task: Single-sample inference
- Framework: PyTorch
- Device: CPU

## 3. Metrics

The following metrics will be collected:

- **p50 latency:** The median inference latency.
- **p95 latency:** The latency below which 95% of measurements fall.
- **p99 latency:** The latency below which 99% of measurements fall.
- **Throughput:** The number of samples processed per second.

A latency histogram will also be created to show the distribution of inference times.

## 4. Benchmark Configuration

| Parameter | Value |
|---|---|
| Random seed | 42 |
| Warm-up runs | 10 |
| Measurement repetitions | 100 |
| Batch size | 1 |
| Device | CPU |

## 5. Controlled Conditions

Before collecting measurements:

- Close unnecessary applications.
- Connect the laptop to its power adapter.
- Use the same model and input data for all measurements.
- Use evaluation mode (`model.eval()`).
- Disable gradient calculation during inference.
- Use the same software environment and hardware.
- Avoid running other demanding tasks during benchmarking.

## 6. Measurement Procedure

1. Load the trained Fashion-MNIST CNN model.
2. Set the random seed to 42.
3. Prepare one input image.
4. Run 10 warm-up inference iterations.
5. Measure 100 individual inference iterations.
6. Calculate p50, p95 and p99 latency.
7. Calculate throughput.
8. Save the measurements and create a latency histogram.

## 7. Limitations

Benchmark results may change depending on CPU temperature, background processes, operating-system activity and hardware conditions. Therefore, the measurements represent the tested environment and are not universal performance values.
