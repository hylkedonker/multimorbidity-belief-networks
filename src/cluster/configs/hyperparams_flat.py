"""Hyperparameters for the flat-prior teacher (`a_0 = K`, `η = 1`).

Both priors are uniform on the simplex:
- emission weights: `w_{kf} ~ Dir(1, ..., 1)` (`η_1 = 1`)
- patient mixtures: `h_i ~ Dir(1, ..., 1)` (`a_0 = E_0 / F_0 = K`, so `a_0 / K = 1`)
"""

from ml_collections import ConfigDict


def get_config() -> ConfigDict:
    """Default hyperparameters of the flat-prior teacher."""
    n_components = 6
    return ConfigDict(
        {
            "NETWORK_SIZE": (n_components,),
            "AMORTIZE_NETWORK": (64, 64),
            "N_SAMPLES": 10_000,
            "TEST_SIZE": 0.5,
            "USE_CLUSTER_PRIOR": False,
            "ETA_1": 1.0,
            "ETA_2": 2.0 / n_components,
            "GAMMA_0": float(n_components),
            "E_0": n_components,
            "F_0": 1.0,
            "N_PARTICLES": 32,
            "TEACHER": ConfigDict({"LEARNING_RATE": 0.05, "NUM_EPOCHS": 2_000}),
            "AMORTIZED": ConfigDict({"LEARNING_RATE": 0.01, "NUM_EPOCHS": 2_000}),
        }
    )
