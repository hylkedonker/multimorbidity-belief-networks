"""Hyperparameters for the amortized belief network variants (`06_amort.py`, `07_cap.py`, `08_uniform.py`, `10_dial.py`, `12_task.py`).

Inherits the shared defaults from `hyperparams.py` and overrides `LEARNING_RATE`
from `0.05` to `0.01` to prevent dying ReLU units in the `(64, 64)` amortizing
MLP under full-batch Adam.
"""

from ml_collections import ConfigDict

from configs.hyperparams import get_config as get_base_config


def get_config() -> ConfigDict:
    """Default hyperparameters of the amortized belief network."""
    cfg = get_base_config()
    cfg.LEARNING_RATE = 0.01
    return cfg
