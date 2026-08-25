"""Fit StepMix Bernoulli LCA on the same 1,000-patient hold-out split as `6_flat.py`.

Train on `X_train_A` and evaluate perplexity on `X_train_B` using class membership
from the training split only (`predict_proba` on `df_train_berno_a`).

Example:
    python3 5_lca.py --seed=42
"""

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

from absl import app, flags, logging
import numpy as np
import pandas as pd
from stepmix.stepmix import StepMix

from metrics import tree_perplexity
from trainer import load_train_holdout_subset
from tree_utils import tree_len
from utils import dataframe_to_pytree, pytree_to_dataframe


FLAGS = flags.FLAGS
flags.DEFINE_string(
    "dataset",
    str(Path(__file__).parent.parent.parent / "artifacts" / "1_classify"),
    "Path to the dataset directory.",
)
flags.DEFINE_integer("seed", 42, "Random seed (must match `6_flat.py`).")
flags.DEFINE_integer("n_samples", 1_000, "Number of patients to keep.")
flags.DEFINE_integer("n_components", 6, "Number of latent classes.")
flags.DEFINE_float("test_size", 0.5, "Hold-out fraction of each patient's observations.")
flags.DEFINE_integer("n_init", 10, "Number of StepMix initializations.")
flags.DEFINE_integer("max_iter", 1_000, "Maximum EM iterations per initialization.")


def counts_to_bernoulli_nan(df: pd.DataFrame) -> pd.DataFrame:
    """Encode two-category count columns as Bernoulli with NaN for missing.

    Args:
        df: Two-level column dataframe of present/absent counts.

    Returns:
        One column per condition: `1` if present, `0` if absent, `NaN` if held out.
    """
    present = df.xs(key="1", axis="columns", level=1)
    is_missing = df.T.groupby(level=0).sum().T == 0
    return present.where(~is_missing, np.nan)


def presence_probs_to_pytree(p_present: pd.DataFrame, columns: pd.MultiIndex) -> dict:
    """Turn P(present) into two-category probability leaves matching `columns`.

    Args:
        p_present: Presence probabilities, one column per condition.
        columns: Two-level columns of the count dataframe (`condition`, `0`/`1`).

    Returns:
        Nested dict of `(n_patients, 2)` probability arrays.
    """
    p_present = p_present.clip(1e-15, 1.0 - 1e-15)
    p_absent = 1.0 - p_present
    df_probs = pd.concat({"0": p_absent, "1": p_present}, axis="columns")
    df_probs = df_probs.swaplevel(0, 1, axis="columns")
    df_probs = df_probs.reindex(columns=columns)
    pytree, _schema = dataframe_to_pytree(df_probs)
    return pytree


def main(_):
    schema, x_train_a, x_train_b = load_train_holdout_subset(
        Path(FLAGS.dataset),
        seed=FLAGS.seed,
        n_samples=FLAGS.n_samples,
        test_size=FLAGS.test_size,
    )
    df_train_a = pytree_to_dataframe(x_train_a, schema)
    df_train_b = pytree_to_dataframe(x_train_b, schema)
    df_train_berno_a = counts_to_bernoulli_nan(df_train_a)
    df_train_berno_b = counts_to_bernoulli_nan(df_train_b)
    logging.info(
        f"Hold-out split: {tree_len(x_train_a)} patients, "
        f"{df_train_berno_a.shape[1]} Bernoulli channels, "
        f"missing(A)={df_train_berno_a.isna().mean().mean():.3f}, "
        f"missing(B)={df_train_berno_b.isna().mean().mean():.3f}."
    )

    latent_class_analysis = StepMix(
        n_components=FLAGS.n_components,
        measurement="bernoulli_nan",
        verbose=1,
        random_state=FLAGS.seed,
        n_init=FLAGS.n_init,
        max_iter=FLAGS.max_iter,
    )
    latent_class_analysis.fit(df_train_berno_a)

    h_lca_a = latent_class_analysis.predict_proba(df_train_berno_a)
    w_lca = latent_class_analysis.get_mm_df()
    w_lca = w_lca.loc["binary_nan", "pis"].transpose()
    w_lca = w_lca[df_train_berno_a.columns]
    p_train_a_lca = pd.DataFrame(
        h_lca_a @ w_lca.to_numpy(),
        columns=w_lca.columns,
        index=df_train_berno_a.index,
    )

    probs = presence_probs_to_pytree(p_train_a_lca, df_train_a.columns)
    pp_train = tree_perplexity(x_train_a, probs)
    pp_holdout = tree_perplexity(x_train_b, probs)
    mean_max_p = h_lca_a.max(axis=-1).mean()
    entropy = (-h_lca_a * np.log(h_lca_a + 1e-15)).sum(axis=-1).mean()
    logging.info(
        f"StepMix LCA: train/perplexity={pp_train:.4f}; "
        f"holdout/perplexity={pp_holdout:.4f}; "
        f"mean_max_p={mean_max_p:.3f}; H[h]={entropy:.3f}"
    )


if __name__ == "__main__":
    app.run(main)
