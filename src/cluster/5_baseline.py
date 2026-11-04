"""Evaluate a single-cluster (`K = 1`) Dirichlet-multinomial baseline.

Each Bernoulli channel `f` has a uniform prior `w_f ~ Dir(1, 1)` (total
pseudo-count of two per channel). By conjugacy, the exact posterior given the
training split `X^A` is:

    p(w_f | X^A) = Dir(1 + Σ_i x_{if,0}^A, 1 + Σ_i x_{if,1}^A).

Hold-out perplexity is evaluated from the posterior predictive distribution:

    p(X_i^B | X^A) = E_{p(w | X^A)}[ Π_{f ∈ B_i} w_{f, x_{if}^B} ].

Example:
    python3 5_baseline.py --seed=42
"""

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

from absl import app, flags, logging
from flax import nnx
from jax import random, tree, vmap
from jax.scipy.special import logsumexp
import jax.numpy as jnp
from ml_collections import config_flags

from trainer import load_train_holdout_subset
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
    32,
    "Number of Monte Carlo draws `w^{(s)} ~ p(w | X^A)`.",
)
config_flags.DEFINE_config_file(
    "config",
    default=str(Path(__file__).parent / "configs" / "hyperparams_flat.py"),
    help_string="Training configuration.",
    lock_config=True,
)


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
    logging.info(f"Single-cluster baseline: η={cfg.ETA_1}, K=1")

    _schema, x_train_a, x_train_b = load_train_holdout_subset(
        Path(FLAGS.dataset),
        seed=FLAGS.seed,
        n_samples=cfg.N_SAMPLES,
        test_size=cfg.TEST_SIZE,
    )
    x_train_a = nnx.State(x_train_a)
    x_train_b = nnx.State(x_train_b)
    m_train = tree_len(x_train_a)
    n_channels = len(tree.leaves(x_train_a.to_pure_dict()))
    logging.info(f"Hold-out split: {m_train} patients, {n_channels} Bernoulli channels.")

    # Conjugate Dirichlet posterior: β_f = η + Σ_i x_{if}^A, shape (1, n_f).
    betas = tree.map(lambda x: cfg.ETA_1 + jnp.sum(x, axis=0, keepdims=True), x_train_a)

    rngs = nnx.Rngs(FLAGS.seed)
    _, key_w = random.split(rngs())
    h_samples = jnp.ones((FLAGS.n_posterior_samples, m_train, 1))
    w_samples = sample_dirichlet_pytree(key_w, betas, FLAGS.n_posterior_samples)

    pp_train = predictive_perplexity(x_train_a, h_samples, w_samples)
    pp_holdout = predictive_perplexity(x_train_b, h_samples, w_samples)

    logging.info(
        f"Baseline (K=1): train/perplexity={pp_train:.4f}; "
        f"holdout/perplexity={pp_holdout:.4f}"
    )


if __name__ == "__main__":
    app.run(main)
