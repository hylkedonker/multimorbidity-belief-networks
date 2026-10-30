"""Fit StepMix Bernoulli LCA on the same 10,000-patient hold-out split as `6_flat.py`.

Train on `X_train_A` and evaluate patient-profile perplexity on `X_train_B` using
class responsibilities `γ_ik = p(z_i = k | X_i^A, θ̂)` from the training split only:

    p_LCA(X_i^B | X_i^A, θ̂) = Σ_k γ_ik Π_{f ∈ B_i} ŵ_{kf, x_if^B}.

Example:
    python3 5_lca.py --seed=42
"""

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

from absl import app, flags, logging
from jax import tree
import jax.numpy as jnp
from jax.scipy.special import logsumexp
import numpy as np
import pandas as pd
from stepmix.stepmix import StepMix

from trainer import load_train_holdout_subset
from tree_utils import sum_leaves, tree_len
from utils import pytree_to_dataframe


FLAGS = flags.FLAGS
flags.DEFINE_string(
    "dataset",
    str(Path(__file__).parent.parent.parent / "artifacts" / "1_classify"),
    "Path to the dataset directory.",
)
flags.DEFINE_integer("seed", 42, "Random seed (must match `6_flat.py`).")
flags.DEFINE_integer("n_samples", 10_000, "Number of patients to keep.")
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


def lca_profile_perplexity(x, gamma, w_present):
    """Patient-profile perplexity `exp(-Σ_i ln Σ_k γ_ik Π_f w_{kf, x_if} / N)`.

    Args:
        x: Count pytree with `(m, 2)` leaves (`0` absent, `1` present).
        gamma: Class responsibilities `p(z_i = k | X_i^A)` of shape `(m, K)`.
        w_present: Class-conditional presence probabilities of shape `(K, F)`.

    Returns:
        Dataset perplexity over all observed tokens in `x`.
    """
    w_present = jnp.clip(w_present, 1e-15, 1.0 - 1e-15)
    log_w = jnp.stack([jnp.log(1.0 - w_present), jnp.log(w_present)], axis=-1)
    leaves = tree.leaves(x)
    class_log_lik = sum(
        xj @ log_w[:, f, :].T for f, xj in enumerate(leaves)
    )
    log_gamma = jnp.where(gamma > 0, jnp.log(gamma), -jnp.inf)
    profile_log_lik = logsumexp(log_gamma + class_log_lik, axis=-1)
    n_total = sum_leaves(tree.map(jnp.sum, x))
    return jnp.exp(-jnp.sum(profile_log_lik) / n_total)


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

    gamma_a = jnp.asarray(latent_class_analysis.predict_proba(df_train_berno_a))
    w_lca = latent_class_analysis.get_mm_df()
    w_lca = w_lca.loc["binary_nan", "pis"].transpose()
    w_present = jnp.asarray(w_lca[df_train_berno_a.columns].to_numpy())

    pp_train = lca_profile_perplexity(x_train_a, gamma_a, w_present)
    pp_holdout = lca_profile_perplexity(x_train_b, gamma_a, w_present)
    mean_max_p = gamma_a.max(axis=-1).mean()
    entropy = -(gamma_a * jnp.log(gamma_a + 1e-15)).sum(axis=-1).mean()
    logging.info(
        f"StepMix LCA: train/perplexity={pp_train:.4f}; "
        f"holdout/perplexity={pp_holdout:.4f}; "
        f"mean_max_p={mean_max_p:.3f}; H[γ]={entropy:.3f}"
    )


if __name__ == "__main__":
    app.run(main)
