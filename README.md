# Multimorbidity Belief Networks

Bayesian belief networks for scalable and interpretable clustering of multimorbidity phenotypes using amortized variational inference in JAX.

## Overview

This repository implements a probabilistic framework to identify patient clusters from large-scale healthcare data. It combines "glass box" explainability with the ability to incorporate prior scientific evidence into the clustering process.

## Analysis Pipeline

To obtain the results presented in the manuscript, execute the following files in order:

1.  **`1_classify.ipynb`**: Preprocess administrative data and map ICD-10 codes to chronic conditions.
2.  **`2_task.py`**: Model training and posterior inference.
3.  **`3_sensitivity_analysis.ipynb`**: Evaluate cluster stability and replicability.
4.  **`4_annotate.ipynb`**: Interpret and visualize the resulting multimorbidity clusters.

## Core Modules

- `amortized_omninomial.py`: Fixed-form amortized variational inference algorithm.
- `nets.py`: Inference neural network architectures.
- `trainer.py`: Optimization and training routines.
- `samplers.py`: Sampling utilities for Bayesian inference.

## Installation

```bash
$(poetry env activate)
```

## License

This project is licensed under the MIT License.
