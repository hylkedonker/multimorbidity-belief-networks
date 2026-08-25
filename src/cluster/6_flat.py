"""Train a sparse teacher with a uniform weight prior on a 1,000-patient subset.

This is the stripped belief network (`build_teacher`) in the latent-class-analysis
limit: `η = 1` and `a_0 = E_0 / F_0 → 0`. Class membership is read from the
training split only (`predict_proba` on `X_train_A`).

Example:
    python3 6_flat.py --seed=42
"""

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

from absl import app, flags, logging
from flax import nnx
from jax import tree
import jax.numpy as jnp
from ml_collections import config_flags

from metrics import tree_perplexity
from trainer import (
    assert_finite,
    build_teacher,
    load_train_holdout_subset,
    train_teacher,
)
from tree_utils import tree_len


FLAGS = flags.FLAGS
flags.DEFINE_string(
    "dataset",
    str(Path(__file__).parent.parent.parent / "artifacts" / "1_classify"),
    "Path to the dataset directory.",
)
flags.DEFINE_integer("seed", 42, "Random seed.")
config_flags.DEFINE_config_file(
    "config",
    default=str(Path(__file__).parent / "configs" / "hyperparams_flat.py"),
    help_string="Training configuration.",
    lock_config=True,
)


def main(_):
    cfg = FLAGS.config
    logging.info(f"Hyperparameters:\n{cfg}")
    a_0 = cfg.E_0 / cfg.F_0
    logging.info(
        f"LCA-limit teacher: η={cfg.ETA_1}, a_0={a_0:g} "
        f"(E_0={cfg.E_0:g}, F_0={cfg.F_0:g}), K={cfg.NETWORK_SIZE[-1]}"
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
    teacher = build_teacher(rngs.params(), x_train_a, cfg, prior_eta1=cfg.ETA_1)
    logging.info("Start training teacher model.")
    train_teacher(rngs(), teacher, x_train_a, cfg.TEACHER)
    assert_finite(teacher)

    # Membership from the training split only; do not pass `x_train_b`.
    probs = teacher.predict_proba(x_train_a)
    pp_train = tree_perplexity(x_train_a, probs)
    pp_holdout = tree_perplexity(x_train_b, probs)

    logging.info(
        f"Teacher flat prior: train/perplexity={pp_train:.4f}; "
        f"holdout/perplexity={pp_holdout:.4f}; "
    )


if __name__ == "__main__":
    app.run(main)
