# Task 1 — Manual Quantization

We selected the weights of the first convolution layer from our trained baseline CNN. The tensor shape was (64, 1, 3, 3).

We applied symmetric quantization with zero-point 0 at 8-bit, 4-bit and 2-bit precision. We reconstructed the weights and measured the Mean Squared Error (MSE).

| Bits  | Per-tensor MSE | Per-channel MSE |
|---    |---:            |---:             |
| 8-bit | 0.00000102     | 0.00000055 |
| 4-bit | 0.00037285     | 0.00017833 |
| 2-bit | 0.02086318     | 0.00894431 |

**Conclusion:**

The results show that quantization error increases when the bit width decreases. Per-channel scaling produced lower MSE than per-tensor scaling at every tested precision. This means that using a separate scale for each output channel can preserve weight values more accurately.