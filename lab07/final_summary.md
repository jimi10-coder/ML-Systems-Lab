# LAB 07 — COMPRESSION: PRUNING AND DISTILLATION

## 1. Experimental Summary

The experiments used the Fashion-MNIST dataset. We trained an oversized CNN as the baseline, applied different pruning methods, and trained a smaller student CNN with and without knowledge distillation.

## 2. Model Comparison

| Model                        | Parameters | Accuracy | Model Size |
|---                           |---:        |---:      |        ---:|
| Baseline CNN                 | 1,173,194 | 91.79% | 4.48 MB |
| Global pruning (90%)         | 1,173,194 | 92.37% | 4.48 MB dense |
| Layer-wise pruning (50%)     | 1,173,194 | 92.63% | 4.48 MB dense |
| Structured pruning (50%)     | 1,173,194 | 92.50% | 4.48 MB dense |
| Student without distillation | 86,282    | 90.84% | 0.33 MB |
| Student with distillation    | 86,282    | 90.83% | 0.33 MB |

*Pruning creates zero weights but does not automatically reduce the model's parameter count or dense checkpoint size.*

## 3. Chapter 9 Efficiency Pillars

### Data
Fashion-MNIST was used for training, validation, and testing. The same dataset was used to compare the baseline, pruned models, and student models.

### Model
Magnitude pruning reduced the number of non-zero weights. Structured pruning removed filters by their L2 norm. Knowledge distillation trained a smaller student model using the teacher's predictions.

The student model had 86,282 parameters compared with 1,173,194 in the teacher, representing approximately 92.6% fewer parameters.

### Compute
Inference latency was measured on the CPU. The baseline latency was approximately 0.99–1.06 ms in the measurements. The normal student measured 0.395 ms, while the distilled student measured 0.867 ms.

Unstructured pruning did not automatically make the dense model faster because standard dense operations still process the tensor dimensions, including zero weights. Sparse storage can reduce file size at high sparsity, but sparse formats also have index overhead.

### Energy
Energy consumption was not measured directly in this experiment. Smaller models and reduced computation may help reduce energy use, but we cannot claim a measured energy improvement from these results.

## 4. Conclusion

The experiments showed that pruning and knowledge distillation can reduce the number of non-zero weights or the size of a model while keeping accuracy close to the baseline.

The best layer-wise pruning result was 92.63% accuracy at 50% sparsity. The structured pruning model achieved 92.50% accuracy after fine-tuning. The student models were much smaller than the baseline and still achieved more than 90% accuracy.

However, reducing the number of weights does not always improve inference speed. The hardware and the operations used to run the model are also important. Overall, model efficiency should be evaluated using accuracy, storage, latency, compute, and energy—not model size alone.

## 5. Experimental Limitation

Test accuracy was monitored during student training. For a more rigorous experiment, validation data should be used during training and the test set should be reserved for final evaluation. Energy consumption was not directly measured.