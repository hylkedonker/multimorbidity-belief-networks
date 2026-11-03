"""Train a single-layer belief network with hyperpriors on the hidden units.

Extends `6_flat.py` by restoring `CapLayer` (`c ~ Gam(e_0, f_0)`,
`r ~ Dir(γ_0 / K)`, `h_i ~ Dir(c r)`) while keeping per-patient parameters
(`FixedParameters`) instead of an amortizing MLP. Hold-out perplexity is
evaluated from the posterior predictive distribution:

    p_BN(X_i^B | X_i^A) = E_{q(h_i | X_i^A) q(w)}[ Π_{f ∈ B_i} (h_i w_f)_{x_if^B} ].

Example:
    python3 7_cap.py --seed=42
"""

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

from absl import app, flags, logging
from flax import nnx
from jax import random, tree, vmap
from jax.nn import softmax
from jax.scipy.special import logsumexp
import jax.numpy as jnp
from ml_collections import config_flags

from trainer import (
    assert_finite,
    build_unamortized,
    load_train_holdout_subset,
    train_teacher,
)
from tree_utils import sample_dirichlet_pytree, sum_leaves, tree_len


FLAGS = flags.FLAGS
flags.DEFINE_string(
    "dataset",
    str(Path(__file__).parent.parent.parent / "artifacts" / "1_classify"),
    "Path to the dataset directory.",
)
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_integer(
    "n_posterior_samples",
    32,  # Small number, because we have a huge number of records.
    "Number of Monte Carlo draws `(h^{(s)}, w^{(s)}) ~ q(h) q(w)`.",
)
config_flags.DEFINE_config_file(
    "config",
    default=str(Path(__file__).parent / "configs" / "hyperparams_flat.py"),
    help_string="Training configuration.",
    lock_config=True,
)


def _sample_posterior(key, model, x_train_a, n_samples: int):
    """Draw `(h^{(s)}, w^{(s)}) ~ q(h | X^A) q(w)`."""
    *_, ln_alpha = model._amortize(x_train_a)
    alpha = jnp.exp(ln_alpha)
    _, betas = model.bottom_layer()

    key_h, key_w = random.split(key)
    h_samples = random.dirichlet(key_h, alpha, shape=(n_samples, len(alpha)))
    w_samples = sample_dirichlet_pytree(key_w, betas, n_samples)
    return h_samples, w_samples


def _profile_log_likelihood(x, h, w):
    """Per-patient log-likelihood `ln Π_f (h_i w_f)_{x_if}` for one draw `(h, w)`."""

    def channel_log_lik(xj, wj):
        log_probs = jnp.log(h @ wj)
        log_probs = jnp.where(jnp.isneginf(log_probs) & (xj == 0.0), 0.0, log_probs)
        return jnp.sum(xj * log_probs, axis=-1)

    return sum_leaves(tree.map(channel_log_lik, x, w))


def predictive_perplexity(x, h_samples, w_samples):
    """Posterior predictive perplexity `exp(-Σ_i ln (1/S Σ_s L_i^{(s)}) / N)`."""
    S = len(h_samples)
    log_lik_draws = vmap(lambda h, w: _profile_log_likelihood(x, h, w))(
        h_samples, w_samples
    )
    log_pred = logsumexp(log_lik_draws, axis=0) - jnp.log(S)
    n_total = sum_leaves(tree.map(jnp.sum, x))
    return jnp.exp(-jnp.sum(log_pred) / n_total)


def main(_):
    cfg = FLAGS.config
    logging.info(f"Hyperparameters:\n{cfg}")
    a_0 = cfg.E_0 / cfg.F_0
    logging.info(
        f"CapLayer teacher: η={cfg.ETA_1}, E[c]={a_0:g} "
        f"(E_0={cfg.E_0:g}, F_0={cfg.F_0:g}), γ_0={cfg.GAMMA_0:g}, "
        f"K={cfg.NETWORK_SIZE[-1]}"
    )

    _schema, x_train_a, x_train_b = load_train_holdout_subset(
        Path(FLAGS.dataset),
        seed=FLAGS.seed,
        n_samples=cfg.N_SAMPLES,
        test_size=cfg.TEST_SIZE,
    )
    x_train_a = nnx.State(x_train_a)
    x_train_b = nnx.State(x_train_b)
    n_channels = len(tree.leaves(x_train_a.to_pure_dict()))
    logging.info(
        f"Hold-out split: {tree_len(x_train_a)} patients, "
        f"{n_channels} Bernoulli channels."
    )

    rngs = nnx.Rngs(FLAGS.seed)
    teacher = build_unamortized(rngs.params(), x_train_a, cfg, prior_eta1=cfg.ETA_1)
    logging.info("Start training CapLayer teacher model.")
    train_teacher(rngs(), teacher, x_train_a, cfg.TEACHER)
    assert_finite(teacher)

    # Membership from the training split only; do not pass `x_train_b`.
    h_samples, w_samples = _sample_posterior(
        rngs(), teacher, x_train_a, FLAGS.n_posterior_samples
    )
    pp_train = predictive_perplexity(x_train_a, h_samples, w_samples)
    pp_holdout = predictive_perplexity(x_train_b, h_samples, w_samples)

    hidden = teacher.transform(x_train_a)
    mean_max_p = hidden.max(axis=-1).mean()
    entropy = -(hidden * jnp.log(hidden + 1e-15)).sum(axis=-1).mean()
    c_mean = jnp.exp(teacher.cap_layer.ln_c_a) / jnp.exp(teacher.cap_layer.ln_c_b)
    r_mean = softmax(teacher.cap_layer.ln_r_conc)

    logging.info(
        f"Teacher cap prior: train/perplexity={pp_train:.4f}; "
        f"holdout/perplexity={pp_holdout:.4f}; "
        f"mean_max_p={mean_max_p:.3f}; H[h]={entropy:.3f}; "
        f"E_q[c]={c_mean:.4g}; E_q[r]={r_mean}"
    )


if __name__ == "__main__":
    app.run(main)
