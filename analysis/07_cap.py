"""Train the full amortized belief network with `CapLayer` hyperpriors.

Extends `06_amort.py` by restoring `CapLayer` with one prior pseudo-count per
patient per cluster (`e_0 = m E_0 = m K`, `f_0 = m F_0 = m`, `γ_0 = m GAMMA_0 = m K`),
keeping the literature-derived weight prior `w_{kf} ~ Dir(η_{kf})` and the
amortizing MLP trained directly on the ELBO. Hold-out perplexity is evaluated
from the posterior predictive distribution:

    p_BN(X_i^B | X_i^A) = E_{q(h_i | X_i^A) q(w)}[ Π_{f ∈ B_i} (h_i w_f)_{x_if^B} ],

where `B_i` is the set of held-out channels observed for patient `i` in `X_i^B`.

Example:
    python3 07_cap.py
"""

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

from absl import app, flags, logging
from flax import nnx
from jax.nn import softmax
import jax.numpy as jnp
from ml_collections import ConfigDict, config_flags

from omninomial_belief_net.metrics import predictive_perplexity
from omninomial_belief_net.trainer import (
    build_model,
    literature_eta,
    load_train_holdout_subset,
    sample_posterior,
    train_model,
)
from omninomial_belief_net.tree_utils import tree_len


FLAGS = flags.FLAGS
flags.DEFINE_string(
    "dataset",
    str(Path(__file__).parent.parent / "artifacts" / "01_classify"),
    "Path to the dataset directory.",
)
config_flags.DEFINE_config_file(
    "config",
    default=str(Path(__file__).parent / "configs" / "hyperparams_amort.py"),
    help_string="Training configuration.",
    lock_config=True,
)


def main(_):
    cfg = FLAGS.config
    logging.info(f"Hyperparameters:\n{cfg}")

    schema, x_train_a, x_train_b = load_train_holdout_subset(
        Path(FLAGS.dataset),
        seed=cfg.SEED,
        m_samples=cfg.M_SAMPLES,
    )
    eta = literature_eta(schema, x_train_a)
    x_train_a = nnx.State(x_train_a)
    x_train_b = nnx.State(x_train_b)
    m_train = tree_len(x_train_a)

    cap_config = ConfigDict(cfg)
    cap_config.update(
        E_0=m_train * cfg.E_0,
        F_0=m_train * cfg.F_0,
        GAMMA_0=m_train * cfg.GAMMA_0,
    )
    a_0 = cap_config.E_0 / cap_config.F_0
    logging.info(
        f"Amortized CapLayer model: E[c]={a_0:g} "
        f"(e_0={cap_config.E_0:g}, f_0={cap_config.F_0:g}), "
        f"γ_0={cap_config.GAMMA_0:g}, K={cfg.NETWORK_SIZE[-1]}, "
        f"amortize={cap_config.AMORTIZE_NETWORK}"
    )

    rngs = nnx.Rngs(cfg.SEED)
    model = build_model(rngs.params(), x_train_a, cap_config, prior_eta1=eta)
    logging.info("Start training amortized CapLayer model.")
    train_model(rngs(), model, x_train_a, cap_config)

    # Membership from the training split only; do not pass `x_train_b`.
    h_samples, w_samples = sample_posterior(
        rngs(), model, x_train_a, cfg.S_POSTERIOR_SAMPLES
    )
    pp_train = predictive_perplexity(x_train_a, h_samples, w_samples)
    pp_holdout = predictive_perplexity(x_train_b, h_samples, w_samples)

    hidden = model.transform(x_train_a)
    mean_max_p = hidden.max(axis=-1).mean()
    entropy = -(hidden * jnp.log(hidden + 1e-15)).sum(axis=-1).mean()
    c_mean = jnp.exp(model.cap_layer.ln_c_a - model.cap_layer.ln_c_b)
    r_mean = softmax(model.cap_layer.ln_r_conc)

    logging.info(
        f"Amortized cap prior: train/perplexity={pp_train:.4f}; "
        f"holdout/perplexity={pp_holdout:.4f}; "
        f"mean_max_p={mean_max_p:.3f}; H[h]={entropy:.3f}; "
        f"E_q[c]={c_mean:.4g}; E_q[r]={r_mean}"
    )


if __name__ == "__main__":
    app.run(main)
