# Task 5 — Model Optimization Comparison

## 1. Objective

The objective of this task was to compare different model optimization techniques and understand their effects on accuracy, inference latency and model size.

We compared seven model variants:
- Baseline CNN
- Globally pruned CNN
- Distilled Student CNN
- Dynamic quantization
- Static quantization
- Pruned + dynamic quantization
- Distilled + dynamic quantization

## 2. Experimental Results

| Model | Accuracy (%) | Latency (ms) | Size (MB) |
|---|---:|---:|---:|
| Baseline | 91.79 | 1.0607 | 4.4796 |
| Pruned (Global 90%) | 92.37 | 0.8071 | 3.2370 |
| Distilled | 90.83 | 0.8666 | 0.3328 |
| Dynamic Quantization | 91.80 | 1.1191 | 2.1824 |
| Static Quantization | 91.91 | 4.2867 | 1.1391 |
| Pruned + Dynamic Quantization | 92.35 | 1.4419 | 2.1818 |
| Distilled + Dynamic Quantization | 90.84 | 0.8624 | 0.1176 |

The pruning size uses the sparse representation reported in Lab 07. The other sizes are serialized model state dictionaries.

## 3. Analysis

The globally pruned model achieved the highest accuracy of 92.37%. It also had lower measured latency than the baseline model.

The distilled model was much smaller than the baseline, reducing its size from approximately 4.48 MB to 0.33 MB, with a small decrease in accuracy.

Dynamic quantization reduced the model size to approximately 2.18 MB while maintaining similar accuracy. However, its measured latency was slightly higher than the original model.

Static quantization achieved 91.91% accuracy and reduced the model size to approximately 1.14 MB. However, it had the highest measured latency in this experiment.

The combination of pruning and dynamic quantization achieved 92.35% accuracy. However, its latency was higher than the baseline.

The distilled model combined with dynamic quantization achieved the smallest size, approximately 0.12 MB, while maintaining 90.84% accuracy.

## 4. Plots

The following plots were generated:

- `accuracy_vs_latency.png` — compares model accuracy and inference latency.
- `model_size_comparison.png` — compares the serialized sizes of the model variants.
- `model_accuracy_comparison.png` — compares test accuracy.

## 5. Deployment Recommendations

| Environment | Recommended model | Reason |
|-------------|-------------------|--------|
| Cloud      | Baseline or pruned CNN | Good accuracy and enough computing resources |
| Edge       | Globally pruned CNN | Good accuracy and measured latency |
| Mobile     | Distilled + dynamic quantization | Very small model size |
| TinyML     | Further optimization required | More compression and hardware testing are necessary |

These recommendations are based on our current CPU experiments. They do not represent direct tests on cloud, mobile or embedded hardware.

## 6. Limitations

The experiments were performed using a CPU and the oneDNN quantization backend.

Latency measurements came from separate experiments, so they are not perfectly controlled comparisons. Model sizes also use different serialization formats, particularly for the sparse pruned model.

Further experiments on target deployment hardware would be necessary to confirm the recommendations.

## 7. Conclusion

This experiment showed that different optimization techniques have different advantages.

Pruning provided the highest accuracy in our comparison. Distillation combined with dynamic quantization produced the smallest model. Dynamic quantization reduced model size while maintaining similar accuracy, but did not always improve inference speed.

The best model depends on the deployment requirements, especially the balance between accuracy, latency and memory usage.