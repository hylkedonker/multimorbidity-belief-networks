"""Train the amortized `CapLayer` belief network across `(m, η_0)` prior-dial settings.

Varies the cohort size `m` (`--config.M_SAMPLES`) and the total prior pseudo-count
`η_0` (`--pseudo_counts`) on the literature-derived weight prior
`w_{kf} ~ Dir(η_{kf})`, where `Σ_l η_{kfl} = η_0`. Writes the posterior marginal
probabilities of the 14 chronic disease categories (`w_{Gk} = 1 - Π_{f ∈ G} w_{kf0}`)
and hold-out perplexity to `--output`.

Example:
    python3 10_dial.py --config.M_SAMPLES=2048 --pseudo_counts=256 --output=runs/dial/n2048_eta256/marginal.tsv
"""

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

from absl import app, flags, logging
from flax import nnx
from jax import random, tree
from jax.nn import softmax
import jax.numpy as jnp
from ml_collections import ConfigDict, config_flags
import numpy as np
import pandas as pd

from metrics import predictive_perplexity
from trainer import (
    build_model,
    literature_eta,
    load_train_holdout_subset,
    sample_posterior,
    train_model,
)
from tree_utils import sample_dirichlet_pytree, tree_len
from utils import pytree_to_dataframe, split_column_level


FLAGS = flags.FLAGS
flags.DEFINE_string(
    "dataset",
    str(Path(__file__).parent.parent.parent / "artifacts" / "1_classify"),
    "Path to the dataset directory.",
)
flags.DEFINE_float(
    "pseudo_counts",
    2.0,
    "Total Dirichlet prior pseudo-count η_0 per Bernoulli channel.",
)
flags.DEFINE_string(
    "output",
    "",
    "Optional TSV path to write the 14-category marginal posterior summary.",
)
flags.DEFINE_integer(
    "s_marginal_samples",
    1024,
    "Number of Dirichlet posterior draws for marginal credible intervals.",
)
config_flags.DEFINE_config_file(
    "config",
    default=str(Path(__file__).parent / "configs" / "hyperparams_amort.py"),
    help_string="Training configuration.",
    lock_config=True,
)


def summarize_category_marginals(
    key,
    betas,
    schema,
    cluster_names: pd.Index,
    prevalence: np.ndarray,
    n_samples: int = 1024,
) -> pd.DataFrame:
    """Compute posterior mean and 95% CI of category probabilities `w_{Gk}`.

    Args:
        key: JAX PRNG key.
        betas: PyTree of Dirichlet concentrations `β_{kf}` of shape `(K, 2)`.
        schema: Column metadata matching `betas`.
        cluster_names: Index of the `K` literature cluster names.
        prevalence: Hard-assignment cluster proportions of shape `(K,)`.
        n_samples: Number of posterior draws `w^{(s)} ~ Dir(β)`.

    Returns:
        DataFrame with columns `cluster`, `category`, `mean`, `lower`, `upper`,
        `prevalence`.
    """
    n_clusters = len(cluster_names)
    w_samples = sample_dirichlet_pytree(key, betas, n_samples)
    w_flat = tree.map(lambda x: x.reshape(n_samples * n_clusters, x.shape[-1]), w_samples)
    df_w = pytree_to_dataframe(w_flat, schema)
    df_w.index = pd.MultiIndex.from_product(
        [range(n_samples), cluster_names], names=["draw", "cluster"]
    )

    df_split = split_column_level(df_w, level_names=["category", "condition"], level=0)
    df_absent = df_split.xs(key="0", level=2, axis="columns")
    group_present = 1.0 - df_absent.T.groupby(level="category").prod().T

    rows = []
    for k, cluster in enumerate(cluster_names):
        draws_k = group_present.xs(key=cluster, level="cluster")
        means = draws_k.mean(axis=0)
        lowers = draws_k.quantile(0.025, axis=0)
        uppers = draws_k.quantile(0.975, axis=0)
        for category in draws_k.columns:
            rows.append(
                {
                    "cluster": cluster,
                    "category": category,
                    "mean": float(means[category]),
                    "lower": float(lowers[category]),
                    "upper": float(uppers[category]),
                    "prevalence": float(prevalence[k]),
                }
            )
    return pd.DataFrame(rows)


def main(_):
    cfg = FLAGS.config
    pseudo_counts = FLAGS.pseudo_counts
    logging.info(f"Hyperparameters:\n{cfg}")

    schema, x_train_a, x_train_b = load_train_holdout_subset(
        Path(FLAGS.dataset),
        seed=cfg.SEED,
        m_samples=cfg.M_SAMPLES,
    )
    eta = literature_eta(schema, x_train_a, pseudo_counts=pseudo_counts)
    x_train_a = nnx.State(x_train_a)
    x_train_b = nnx.State(x_train_b)
    m_train = tree_len(x_train_a)

    cap_config = ConfigDict(cfg)
    cap_config.update(
        E_0=m_train * cfg.E_0,
        F_0=m_train * cfg.F_0,
        GAMMA_0=m_train * cfg.GAMMA_0,
    )
    a_0 = cap_config.E_0 / cap_config.F_0
    logging.info(
        f"Prior-dial CapLayer model: m={m_train}, η_0={pseudo_counts:g}, "
        f"E[c]={a_0:g} (e_0={cap_config.E_0:g}, f_0={cap_config.F_0:g}), "
        f"γ_0={cap_config.GAMMA_0:g}, K={cfg.NETWORK_SIZE[-1]}"
    )

    rngs = nnx.Rngs(cfg.SEED)
    # Initialize parameters at the reference scale (η_0 = 2) so all dial rows
    # share identical initial weights and avoid loggamma underflow when η_0 < 1.
    eta_init = literature_eta(schema, x_train_a, pseudo_counts=2.0)
    model = build_model(rngs.params(), x_train_a, cap_config, prior_eta1=eta_init)
    model.bottom_layer.η = nnx.data(eta)
    train_model(rngs(), model, x_train_a, cap_config)

    h_samples, w_samples = sample_posterior(
        rngs(), model, x_train_a, cfg.S_POSTERIOR_SAMPLES
    )
    pp_train = predictive_perplexity(x_train_a, h_samples, w_samples)
    pp_holdout = predictive_perplexity(x_train_b, h_samples, w_samples)

    hidden = np.asarray(model.transform(x_train_a))
    mean_max_p = float(hidden.max(axis=-1).mean())
    entropy = float(-(hidden * np.log(hidden + 1e-15)).sum(axis=-1).mean())
    c_mean = float(jnp.exp(model.cap_layer.ln_c_a - model.cap_layer.ln_c_b))
    r_mean = jnp.asarray(softmax(model.cap_layer.ln_r_conc))

    logging.info(
        f"Prior dial (m={m_train}, η_0={pseudo_counts:g}): "
        f"train/perplexity={pp_train:.4f}; "
        f"holdout/perplexity={pp_holdout:.4f}; "
        f"mean_max_p={mean_max_p:.3f}; H[h]={entropy:.3f}; "
        f"E_q[c]={c_mean:.4g}; E_q[r]={r_mean}"
    )

    if FLAGS.output:
        from trainer import get_cluster_prior

        cluster_names = get_cluster_prior().index
        hard_assign = hidden.argmax(axis=-1)
        prevalence = np.bincount(hard_assign, minlength=len(cluster_names)) / m_train
        _, betas = model.bottom_layer()
        df_marginal = summarize_category_marginals(
            rngs(),
            betas,
            schema,
            cluster_names=cluster_names,
            prevalence=prevalence,
            n_samples=FLAGS.s_marginal_samples,
        )
        df_marginal["patients"] = m_train
        df_marginal["pseudo_counts"] = pseudo_counts
        df_marginal["train_perplexity"] = float(pp_train)
        df_marginal["holdout_perplexity"] = float(pp_holdout)
        out_path = Path(FLAGS.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_marginal.to_csv(out_path, sep="\t", index=False)
        logging.info(f"Wrote marginal summary to {out_path}")


if __name__ == "__main__":
    app.run(main)
