"""Train the full amortized belief network on the complete training dataset.

Trains the `CapLayer` belief network with one prior pseudo-count per patient per
cluster (`e_0 = m E_0 = m K`, `f_0 = m F_0 = m`, `γ_0 = m GAMMA_0 = m K`), the
literature-derived weight prior `w_{kf} ~ Dir(η_{kf})`, and the amortizing MLP
optimized directly on the ELBO with mini-batch Adam. Logs are sent to Weights &
Biases (`wandb`), and the fitted `OmninomialBeliefNetwork` is saved in
`--workdir`.

Example:
    python3 12_task.py --seed=20260117 --workdir=artifacts/12_task/
"""

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

from absl import app, flags, logging
from ml_collections import config_flags
import wandb

from omninomial_belief_net.estimator import OmninomialBeliefNetwork
from omninomial_belief_net.trainer import get_cluster_prior
from omninomial_belief_net.utils import read_multinomial_parquet


FLAGS = flags.FLAGS
flags.DEFINE_string(
    "workdir",
    str(Path(__file__).parent.parent / "artifacts" / "12_task"),
    "Directory to store model checkpoints.",
)
flags.DEFINE_string(
    "dataset",
    str(Path(__file__).parent.parent / "artifacts" / "01_classify"),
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

    dataset_dir = Path(FLAGS.dataset)
    df_train = read_multinomial_parquet(dataset_dir / "train.parquet")
    df_dev = read_multinomial_parquet(dataset_dir / "dev.parquet")
    n_extra_clusters = cfg.NETWORK_SIZE[-1] - 6
    assert n_extra_clusters >= 0
    weights_concentration = get_cluster_prior(n_extra_clusters=n_extra_clusters)

    m_train = len(df_train)
    wandb_config = {
        **dict(cfg),
        "SEED": FLAGS.seed,
        "E_0": m_train * cfg.E_0,
        "F_0": m_train * cfg.F_0,
        "GAMMA_0": m_train * cfg.GAMMA_0,
    }
    wandb.init(project="multimorbidity", config=wandb_config, resume="allow")

    checkpoint_dir = Path(FLAGS.workdir) / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_name_prefix = (
        wandb.run.name if wandb.run.name is not None else "checkpoint"
    )

    model = OmninomialBeliefNetwork.from_config(
        cfg, weights_concentration=weights_concentration, random_state=FLAGS.seed
    )
    model.fit(df_train, eval_set=df_dev, log_wandb=True)

    checkpoint_path = checkpoint_dir / f"{checkpoint_name_prefix}-model"
    model.save(checkpoint_path)
    logging.info(f"Saved checkpoint to {checkpoint_path}")


if __name__ == "__main__":
    app.run(main)
