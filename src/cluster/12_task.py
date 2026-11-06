"""Train the full amortized belief network on the complete training dataset.

Trains the `CapLayer` belief network with one prior pseudo-count per patient per
cluster (`e_0 = m E_0 = m K`, `f_0 = m F_0 = m`, `γ_0 = m GAMMA_0 = m K`), the
literature-derived weight prior `w_{kf} ~ Dir(η_{kf})`, and the amortizing MLP
optimized directly on the ELBO with mini-batch Adam. Logs are sent to Weights &
Biases (`wandb`), and model states are saved as Orbax checkpoints in
`--workdir`.

Example:
    python3 12_task.py --seed=20260117 --workdir=artifacts/12_task/
"""

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

from absl import app, flags, logging
from flax import nnx
import jax.numpy as jnp
from ml_collections import ConfigDict, config_flags
import optax
import orbax.checkpoint as ocp
import wandb

from trainer import (
    assert_finite,
    build_model,
    eval_step,
    literature_eta,
    load_dataset,
    train_step,
)
from tree_utils import tree_len
from utils import next_batch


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
    wandb.login()
    cfg = FLAGS.config
    logging.info(f"Hyperparameters:\n{cfg}")

    rngs = nnx.Rngs(FLAGS.seed)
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

    wandb_resume = "allow"
    wandb.init(project="multimorbidity", config=dict(cap_config), resume=wandb_resume)

    checkpoint_dir = Path(FLAGS.workdir) / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_name_prefix = (
        wandb.run.name if wandb.run.name is not None else "checkpoint"
    )

    model = build_model(rngs.params(), x_train, cap_config, prior_eta1=eta)
    optimizer = nnx.Optimizer(
        model, optax.adam(cap_config.LEARNING_RATE), wrt=nnx.Param
    )
    metrics = nnx.MultiMetric(
        loss=nnx.metrics.Average("loss"), perplexity=nnx.metrics.Average("perplexity")
    )

    logging.info("Start training amortized CapLayer model on full dataset.")

    steps_per_epoch = m_train // cap_config.BATCH_SIZE

    for t in range(cap_config.NUM_EPOCHS):
        shuffled_indices = rngs.permutation(jnp.arange(m_train))
        for i in range(steps_per_epoch):
            x_batch = next_batch(i, shuffled_indices, cap_config.BATCH_SIZE, x_train)
            train_step(rngs(), model, x_batch, optimizer, metrics)
            assert_finite(model)

            step = t * steps_per_epoch + i

        wandb_metrics = {}
        metrics.reset()
        eval_step(rngs(), model, x_train, metrics)
        for metric, value in metrics.compute().items():
            wandb_metrics[f"train/{metric}"] = value
        info = "; ".join(f"{m}: {v:.4f}" for m, v in wandb_metrics.items())
        logging.info(f"Train (epoch {t}): {info}")
        metrics.reset()

        eval_step(rngs(), model, x_dev, metrics)
        for metric, value in metrics.compute().items():
            wandb_metrics[f"dev/{metric}"] = value
        info = "; ".join(f"{m}: {v:.4f}" for m, v in wandb_metrics.items())
        logging.info(f"Dev (epoch {t}): {info}")
        metrics.reset()

        wandb.log(wandb_metrics, step=step)
    logging.info("Finished training!")

    checkpoint_path = (checkpoint_dir / (checkpoint_name_prefix + "-model")).absolute()
    checkpointer = ocp.StandardCheckpointer()
    _, state = nnx.split(model)
    checkpointer.save(str(checkpoint_path), jax.device_get(state))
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
