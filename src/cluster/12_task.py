"""Train the full amortized belief network on the complete training dataset.

Trains the `CapLayer` belief network with one prior pseudo-count per patient per
cluster (`e_0 = m E_0 = m K`, `f_0 = m F_0 = m`, `γ_0 = m GAMMA_0 = m K`), the
literature-derived weight prior `w_{kf} ~ Dir(η_{kf})`, and the amortizing MLP
optimized directly on the ELBO with mini-batch Adam. Model states are saved as
Orbax checkpoints in `--workdir`.

Example:
    python3 12_task.py --seed=20260117 --workdir=artifacts/12_task/
"""

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

from absl import app, flags, logging
from flax import nnx
from jax.nn import softmax
import jax.numpy as jnp
from ml_collections import ConfigDict, config_flags
import orbax.checkpoint as ocp

from metrics import tree_perplexity
from trainer import (
    build_model,
    literature_eta,
    load_dataset,
    train_model,
)
from tree_utils import tree_len


FLAGS = flags.FLAGS
flags.DEFINE_string(
    "workdir",
    str(Path(__file__).parent.parent.parent / "artifacts" / "12_task"),
    "Directory to store model data.",
)
flags.DEFINE_string(
    "dataset",
    str(Path(__file__).parent.parent.parent / "artifacts" / "01_classify"),
    "Path to the dataset directory.",
)
flags.DEFINE_integer("seed", 42, "Random seed.")
config_flags.DEFINE_config_file(
    "config",
    default=str(Path(__file__).parent / "configs" / "hyperparams_amort.py"),
    help_string="Training configuration.",
    lock_config=True,
)


def main(_):
    cfg = FLAGS.config
    logging.info(f"Hyperparameters:\n{cfg}")

    schema, x_train, x_dev = load_dataset(Path(FLAGS.dataset))
    n_extra_clusters = cfg.NETWORK_SIZE[-1] - 6
    assert n_extra_clusters >= 0
    eta = literature_eta(schema, x_train, n_extra_clusters)
    m_train = tree_len(x_train)

    cap_config = ConfigDict(cfg)
    cap_config.update(
        SEED=FLAGS.seed,
        E_0=m_train * cfg.E_0,
        F_0=m_train * cfg.F_0,
        GAMMA_0=m_train * cfg.GAMMA_0,
    )
    a_0 = cap_config.E_0 / cap_config.F_0
    logging.info(
        f"Amortized CapLayer model: seed={FLAGS.seed}, E[c]={a_0:g} "
        f"(e_0={cap_config.E_0:g}, f_0={cap_config.F_0:g}), "
        f"γ_0={cap_config.GAMMA_0:g}, K={cfg.NETWORK_SIZE[-1]}, "
        f"amortize={cap_config.AMORTIZE_NETWORK}"
    )

    rngs = nnx.Rngs(FLAGS.seed)
    model = build_model(rngs.params(), x_train, cap_config, prior_eta1=eta)
    logging.info("Start training amortized CapLayer model on full dataset.")
    train_model(rngs(), model, x_train, cap_config)

    pp_train = tree_perplexity(x_train, model.predict_proba(x_train))
    pp_dev = tree_perplexity(x_dev, model.predict_proba(x_dev))

    hidden = model.transform(x_train)
    mean_max_p = hidden.max(axis=-1).mean()
    entropy = -(hidden * jnp.log(hidden + 1e-15)).sum(axis=-1).mean()
    c_mean = jnp.exp(model.cap_layer.ln_c_a - model.cap_layer.ln_c_b)
    r_mean = softmax(model.cap_layer.ln_r_conc)

    logging.info(
        f"Finished training: train/perplexity={pp_train:.4f}; "
        f"dev/perplexity={pp_dev:.4f}; "
        f"mean_max_p={mean_max_p:.3f}; H[h]={entropy:.3f}; "
        f"E_q[c]={c_mean:.4g}; E_q[r]={r_mean}"
    )

    checkpoint_dir = Path(FLAGS.workdir) / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = (checkpoint_dir / f"seed-{FLAGS.seed}-model").absolute()
    checkpointer = ocp.StandardCheckpointer()
    _, state = nnx.split(model)
    checkpointer.save(str(checkpoint_path), state)
    checkpointer.wait_until_finished()
    logging.info(f"Saved checkpoint to {checkpoint_path}")

    # Test that we can restore the state.
    # import chex

    # model_template = nnx.eval_shape(lambda: model)
    # _, template = nnx.split(model_template)
    # state_reconstr = checkpointer.restore(str(checkpoint_path), template)
    # chex.assert_trees_all_close(state, state_reconstr)


if __name__ == "__main__":
    app.run(main)
