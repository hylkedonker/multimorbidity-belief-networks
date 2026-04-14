from ml_collections import ConfigDict


def get_config() -> ConfigDict:
    """Default hyperparameters of model."""
    n_components = 6
    return ConfigDict(
        {
            "NETWORK_SIZE": (n_components,),
            "AMORTIZE_NETWORK": (300, 300, 300),
            "LEARNING_RATE": 0.0001,
            "ADAM_BETA_1": 0.9,
            "ADAM_BETA_2": 0.999,
            "NUM_EPOCHS": 2_000,
            # Use cluster-based prior from literature (True) or simple tuple prior (False)
            "USE_CLUSTER_PRIOR": True,
            # Fallback simple prior when USE_CLUSTER_PRIOR=False
            # Minimal 3 conditions (but not necessarily chronic).
            # We consider 81 categories.
            # Two pseudo counts.
            # -> (156/81, 6/81)
            # We expect roughly 3/81 chance that condition is present.
            "ETA_1": (156.0 / 81, 6.0 / 81),
            "ETA_2": 2.0 / n_components,
            "GAMMA_0": n_components + 1.0,
            "E_0": 2.0,
            "F_0": 1.0,
            "BATCH_SIZE": 64,
            # "EPOCHS_PER_CHECKPOINT": 10000,
            # Number of Monte Carlo samples to estimate loss.
            "N_PARTICLES": 32,
            "STUDENT": ConfigDict(
                {"LEARNING_RATE": 0.001, "NUM_EPOCHS": 200, "BATCH_SIZE": 64}
            ),
            "TEACHER": ConfigDict({"LEARNING_RATE": 0.05, "NUM_EPOCHS": 1000}),
        }
    )
