"""Evaluate a single-cluster (`K = 1`) Dirichlet-multinomial baseline.

Each Bernoulli channel `f` has a uniform prior `w_f ~ Dir(1, 1)` (total
pseudo-count of two per channel). By conjugacy, the exact posterior given the
training split `X^A` is:

    p(w_f | X^A) = Dir(1 + Σ_i x_{if,0}^A, 1 + Σ_i x_{if,1}^A).

Hold-out perplexity is evaluated from the posterior predictive distribution:

    p(X_i^B | X^A) = E_{p(w | X^A)}[ Π_{f ∈ B_i} w_{f, x_{if}^B} ],

where `B_i` is the set of held-out channels observed for patient `i` in `X_i^B`.

Example:
    python3 02_baseline.py
"""

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

from absl import app, flags, logging
from flax import nnx
from jax import random, tree
import jax.numpy as jnp
from ml_collections import config_flags

from omninomial_belief_net.metrics import predictive_perplexity
from omninomial_belief_net.trainer import load_train_holdout_subset
from omninomial_belief_net.tree_utils import sample_dirichlet_tree, tree_len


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
    logging.info(f"Single-cluster baseline: η={cfg.ETA_1}, K=1")

    _schema, x_train_a, x_train_b = load_train_holdout_subset(
        Path(FLAGS.dataset),
        seed=cfg.SEED,
        m_samples=cfg.M_SAMPLES,
    )
    x_train_a = nnx.State(x_train_a)
    x_train_b = nnx.State(x_train_b)
    m_train = tree_len(x_train_a)

    # Conjugate Dirichlet posterior: β_f = η + Σ_i x_{if}^A, shape (1, n_f).
    betas = tree.map(lambda x: cfg.ETA_1 + jnp.sum(x, axis=0, keepdims=True), x_train_a)

    rngs = nnx.Rngs(cfg.SEED)
    _, key_w = random.split(rngs())
    S_posterior_samples = cfg.S_POSTERIOR_SAMPLES
    h_samples = jnp.ones((S_posterior_samples, m_train, 1))
    w_samples = sample_dirichlet_tree(key_w, betas, shape=(S_posterior_samples, 1))

    pp_train = predictive_perplexity(x_train_a, h_samples, w_samples)
    pp_holdout = predictive_perplexity(x_train_b, h_samples, w_samples)

    logging.info(
        f"Baseline (K=1): train/perplexity={pp_train:.4f}; "
        f"holdout/perplexity={pp_holdout:.4f}"
    )


if __name__ == "__main__":
    app.run(main)
