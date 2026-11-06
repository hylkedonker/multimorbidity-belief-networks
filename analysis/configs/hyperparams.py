"""Default hyperparameters shared across the clustering ablation.

Priors are uniform on the simplex by default:
- emission weights: `w_{kf} ~ Dir(1, ..., 1)` (`η_1 = 1`)
- patient mixtures: `h_i ~ Dir(1, ..., 1)` (`a_0 = E_0 / F_0 = K`, so `a_0 / K = 1`)
"""

from ml_collections import ConfigDict


def get_config() -> ConfigDict:
    """Default hyperparameters of the multimorbidity belief network."""
    n_components = 6
    return ConfigDict(
        {
            "SEED": 42,
            "M_SAMPLES": 10_000,
            "S_POSTERIOR_SAMPLES": 32,
            "NETWORK_SIZE": (n_components,),
            "AMORTIZE_NETWORK": (64, 64),
            "ETA_1": 1.0,
            "GAMMA_0": float(n_components),
            "E_0": n_components,
            "F_0": 1.0,
            "N_PARTICLES": 32,
            "LEARNING_RATE": 0.05,
            "NUM_EPOCHS": 2_000,
        }
    )
