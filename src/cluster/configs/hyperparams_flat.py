"""Hyperparameters for the sparse teacher with a flat weight prior.

Latent class analysis is the limit of the belief network with:
- a uniform Dirichlet prior on the emission weights (`η = 1`)
- sparse patient assignments (`h ~ Dir((a_0 / K) 1)` with `a_0 = E_0 / F_0 → 0`)
"""

from ml_collections import ConfigDict


def get_config() -> ConfigDict:
    """Default hyperparameters of the flat-prior teacher."""
    n_components = 6
    return ConfigDict(
        {
            "NETWORK_SIZE": (n_components,),
            "AMORTIZE_NETWORK": (64, 64),
            "N_SAMPLES": 1_000,
            "TEST_SIZE": 0.5,
            "USE_CLUSTER_PRIOR": False,
            "ETA_1": 1.0,
            "ETA_2": 2.0 / n_components,
            "GAMMA_0": 1.0e4,
            "E_0": 1e-4,
            "F_0": 1.0,
            "N_PARTICLES": 32,
            "TEACHER": ConfigDict({"LEARNING_RATE": 0.05, "NUM_EPOCHS": 2_000}),
        }
    )
