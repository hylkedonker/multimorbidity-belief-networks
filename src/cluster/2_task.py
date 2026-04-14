"""Train the multimorbidity clustering model end-to-end.

Requires a dataset directory containing `train.parquet` and `dev.parquet`
(these data cannot be shared due to patient privacy). Logs are sent to Weights
& Biases (`wandb`), and model states are saved as Orbax checkpoints in
`--workdir`.

Example:
    python3 task.py --seed=20260117 --workdir=artifacts/clustering/2_train/
"""

import jax

jax.config.update("jax_enable_x64", True)

from pathlib import Path

from absl import app, flags, logging
from flax import nnx
from jax import tree
import jax.numpy as jnp
from ml_collections import config_flags
import optax
import orbax.checkpoint as ocp
import wandb
from tree_utils import tree_len
from trainer import (
    assert_finite,
    build_model,
    build_teacher,
    eval_step,
    get_cluster_prior,
    load_dataset,
    train_step,
    train_student,
    train_teacher,
)
from utils import dataframe_to_pytree, next_batch, pytree_to_dataframe


FLAGS = flags.FLAGS
flags.DEFINE_string("workdir", "/mnt/output/", "Directory to store model data.")
flags.DEFINE_string(
    "dataset",
    str(
        Path(__file__).parent.parent.parent / "artifacts" / "clustering" / "1_classify"
    ),
    "Path to the dataset directory.",
)
flags.DEFINE_integer("seed", 42, "Random seed.")
config_flags.DEFINE_config_file(
    "config",
    default=str(Path(__file__).parent / "configs" / "hyperparams.py"),
    help_string="Training configuration.",
    lock_config=True,
)


def main(_):
    wandb.login()
    cfg = FLAGS.config
    logging.info(f"Hyperparameters:\n{cfg}")

    rngs = nnx.Rngs(FLAGS.seed)
    schema, X_train, X_dev = load_dataset(Path(FLAGS.dataset))

    n_extra_clusters = cfg.NETWORK_SIZE[-1] - 6
    assert n_extra_clusters >= 0

    # Compute eta based on config flag
    if cfg.USE_CLUSTER_PRIOR:
        df_train = pytree_to_dataframe(X_train.to_pure_dict(), schema)
        prior = get_cluster_prior(n_extra_clusters)
        # Make sure prior is ordered the same as the training data.
        prior = prior[df_train.columns]
        eta, schema_prior = dataframe_to_pytree(prior)
        eta = nnx.State(eta)
        assert tree.all(tree.map(lambda x, y: jnp.all(x == y), schema, schema_prior))
    else:
        eta = cfg.ETA_1  # Use simple tuple prior

    wandb_resume = "allow"
    wandb.init(project="multimorbidity", config=dict(cfg), resume=wandb_resume)

    checkpoint_dir = Path(FLAGS.workdir) / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_name_prefix = (
        wandb.run.name if wandb.run.name is not None else "checkpoint"
    )

    # Model that we want to train.
    target_model = build_model(rngs(), X_train, cfg, prior_eta1=eta)

    logging.info("Start training teacher model.")
    teacher = build_teacher(rngs.params(), X_train, cfg, prior_eta1=eta)
    train_teacher(rngs(), teacher, X_train, cfg.TEACHER)
    y_teacher = teacher.amortiser.logits.get_value()

    logging.info("Start training student model.")
    student = target_model.amortiser
    train_student(rngs(), student, X_train, y_teacher, cfg.STUDENT)

    target_model.bottom_layer = teacher.bottom_layer
    target_model.amortiser = student

    adam = optax.adam(cfg.LEARNING_RATE, b1=cfg.ADAM_BETA_1, b2=cfg.ADAM_BETA_2)
    optimizer = nnx.Optimizer(target_model, adam, wrt=nnx.Param)
    metrics = nnx.MultiMetric(
        loss=nnx.metrics.Average("loss"), perplexity=nnx.metrics.Average("perplexity")
    )

    # Evaluate model before training.
    eval_step(rngs(), target_model, X_train, metrics)
    pp_train = metrics.compute()["perplexity"]
    metrics.reset()
    eval_step(rngs(), target_model, X_dev, metrics)
    pp_dev = metrics.compute()["perplexity"]
    metrics.reset()
    logging.info(
        f"Performance student model: "
        f"train/perplexity: {pp_train:.4f}; "
        f"dev/perplexity: {pp_dev:.4f}"
    )

    logging.info("Start training target model.")

    m_train = tree_len(X_train)
    steps_per_epoch = m_train // cfg.BATCH_SIZE

    for t in range(cfg.NUM_EPOCHS):
        shuffled_indices = rngs.permutation(jnp.arange(m_train))
        for i in range(steps_per_epoch):
            x_batch = next_batch(i, shuffled_indices, cfg.BATCH_SIZE, X_train)
            train_step(rngs(), target_model, x_batch, optimizer, metrics)
            assert_finite(target_model)

            step = t * steps_per_epoch + i

        wandb_metrics = {}
        metrics.reset()
        eval_step(rngs(), target_model, X_train, metrics)
        for metric, value in metrics.compute().items():
            wandb_metrics[f"train/{metric}"] = value
        info = "; ".join(f"{m}: {v:.4f}" for m, v in wandb_metrics.items())
        logging.info(f"Train (epoch {t}): {info}")
        metrics.reset()

        eval_step(rngs(), target_model, X_dev, metrics)
        for metric, value in metrics.compute().items():
            wandb_metrics[f"dev/{metric}"] = value
        info = "; ".join(f"{m}: {v:.4f}" for m, v in wandb_metrics.items())
        logging.info(f"Dev (epoch {t}): {info}")
        metrics.reset()

        wandb.log(wandb_metrics, step=step)
    logging.info("Finished training!")

    checkpoint_path = (checkpoint_dir / (checkpoint_name_prefix + "-model")).absolute()
    checkpointer = ocp.StandardCheckpointer()
    _, state = nnx.split(target_model)
    checkpointer.save(str(checkpoint_path), state)
    checkpointer.wait_until_finished()

    # Test that we can restore the state.
    # import chex

    # model_template = nnx.eval_shape(lambda: target_model)
    # _, template = nnx.split(model_template)
    # state_reconstr = checkpointer.restore(str(checkpoint_path), template)
    # chex.assert_trees_all_close(state, state_reconstr)


if __name__ == "__main__":
    app.run(main)
