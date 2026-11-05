# Multimorbidity Belief Networks

Bayesian belief networks for scalable and interpretable clustering of multimorbidity phenotypes using amortized variational inference in JAX.

## Overview

This repository implements a probabilistic framework to identify patient clusters from large-scale healthcare data. It combines "glass box" explainability with the ability to incorporate prior scientific evidence into the clustering process.

## Analysis Pipeline

To obtain the results presented in the manuscript, execute the following files in order:

1.  **`01_classify.ipynb`**: Preprocess administrative data and map ICD-10 codes to chronic conditions.
2.  **`02_baseline.py`**: Evaluate the single-cluster ($K = 1$) Dirichlet-multinomial baseline on the $50\% : 50\%$ within-patient split.
3.  **`03_lca.py`**: Fit Bernoulli latent class analysis (`StepMix`) on the within-patient split.
4.  **`04_flat.py`**: Train the unamortized belief network with a uniform emission prior.
5.  **`05_prior.py`**: Train the unamortized belief network with the literature-derived emission prior.
6.  **`06_amort.py`**: Train the amortized belief network with a flat top layer and the literature emission prior.
7.  **`07_cap.py`**: Train the full amortized `CapLayer` belief network with the literature emission prior.
8.  **`08_uniform.py`**: Train the full amortized `CapLayer` belief network with a uniform emission prior.
9.  **`09_figures.py`**: Generate the ablation perplexity curves and summary table.
10. **`10_dial.py`**: Sweep cohort size $m$ and prior pseudo-count $\eta_0$ to evaluate the prior as a continuous dial.
11. **`11_dial_figures.py`**: Render the $4 \times 4$ prior-dial marginal sparkbar matrix figure.
12. **`12_task.py`**: Train the full amortized `CapLayer` belief network on the complete cohort and save checkpoints.
13. **`13_sensitivity_analysis.ipynb`**: Evaluate cluster stability and replicability across random seeds.
14. **`14_annotate.ipynb`**: Interpret and visualize the resulting multimorbidity phenotypes and demographic associations.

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
