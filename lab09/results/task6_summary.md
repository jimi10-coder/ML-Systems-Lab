# Task 6 – Energy and Carbon Estimation

## Objective
The objective was to estimate the energy-related carbon emissions of one model training run and one inference run using CodeCarbon.

## Configuration
- Model: OversizedCNN
- Dataset: Fashion-MNIST
- Device: CPU
- CPU threads: 10
- Random seed: 42

## Training Measurement
- Training samples: 55,000
- Batch size: 128
- Epochs: 5
- Optimizer: Adam
- Learning rate: 0.001
- Estimated emissions: **0.00226504 kg CO₂eq**

Training loss decreased from 0.4379 in the first epoch to 0.1543 in the fifth epoch.

## Inference Measurement
- Workload: 100 forward passes using one sample
- Estimated emissions: **0.00000098 kg CO₂eq**

## Limitations

CodeCarbon provides estimated emissions rather than direct measurements of electricity consumption. The results can depend on hardware, background processes, measurement duration, and the electricity carbon-intensity data.

The training and inference measurements also represent different workloads, so they should not be treated as a direct per-operation comparison.

## Conclusion

The experiment showed that CodeCarbon can estimate emissions for both training and inference. The five-epoch training run produced higher estimated emissions than the short inference experiment.