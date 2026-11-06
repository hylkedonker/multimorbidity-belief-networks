"""Train an unamortized belief network with the literature emission prior.

Uses the uniform Dirichlet prior `h_i ~ Dir(1)` (`a_0 = E_0 / F_0 = K`) for
patient mixtures (`FixedParameters`, no `CapLayer`), and the literature-derived
cluster prior `w_{kf} ~ Dir(η_{kf})` (total pseudo-count of two per channel)
from `get_cluster_prior`. Hold-out perplexity is evaluated from the posterior
predictive distribution:

    p_BN(X_i^B | X_i^A) = E_{q(h_i | X_i^A) q(w)}[ Π_{f ∈ B_i} (h_i w_f)_{x_if^B} ],

where `B_i` is the set of held-out channels observed for patient `i` in `X_i^B`.

Example:
    python3 05_prior.py
"""

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

from absl import app, flags, logging
from flax import nnx
import jax.numpy as jnp
from ml_collections import config_flags

from omninomial_belief_net.metrics import predictive_perplexity
from omninomial_belief_net.trainer import (
    build_flat_unamortized,
    literature_eta,
    load_train_holdout_subset,
    sample_posterior,
    train_model,
)


FLAGS = flags.FLAGS
flags.DEFINE_string(
    "dataset",
    str(Path(__file__).parent.parent / "artifacts" / "01_classify"),
    "Path to the dataset directory.",
)
config_flags.DEFINE_config_file(
    "config",
    default=str(Path(__file__).parent / "configs" / "hyperparams.py"),
    help_string="Training configuration.",
    lock_config=True,
)


def main(_):
    cfg = FLAGS.config
    logging.info(f"Hyperparameters:\n{cfg}")
    a_0 = cfg.E_0 / cfg.F_0
    logging.info(
        f"Literature-prior model: a_0={a_0:g} "
        f"(E_0={cfg.E_0:g}, F_0={cfg.F_0:g}), K={cfg.NETWORK_SIZE[-1]}"
    )

    schema, x_train_a, x_train_b = load_train_holdout_subset(
        Path(FLAGS.dataset),
        seed=cfg.SEED,
        m_samples=cfg.M_SAMPLES,
    )
    eta = literature_eta(schema, x_train_a)
    x_train_a = nnx.State(x_train_a)
    x_train_b = nnx.State(x_train_b)

    rngs = nnx.Rngs(cfg.SEED)
    model = build_flat_unamortized(rngs.params(), x_train_a, cfg, prior_eta1=eta)
    logging.info("Start training literature-prior model.")
    train_model(rngs(), model, x_train_a, cfg)

    # Membership from the training split only; do not pass `x_train_b`.
    h_samples, w_samples = sample_posterior(
        rngs(), model, x_train_a, cfg.S_POSTERIOR_SAMPLES
    )
    pp_train = predictive_perplexity(x_train_a, h_samples, w_samples)
    pp_holdout = predictive_perplexity(x_train_b, h_samples, w_samples)

    hidden = model.transform(x_train_a)
    mean_max_p = hidden.max(axis=-1).mean()
    entropy = -(hidden * jnp.log(hidden + 1e-15)).sum(axis=-1).mean()

    logging.info(
        f"Literature weight prior: train/perplexity={pp_train:.4f}; "
        f"holdout/perplexity={pp_holdout:.4f}; "
        f"mean_max_p={mean_max_p:.3f}; H[h]={entropy:.3f}"
    )


if __name__ == "__main__":
    app.run(main)
