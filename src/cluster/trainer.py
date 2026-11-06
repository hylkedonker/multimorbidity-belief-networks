from pathlib import Path

from absl import logging
from flax import nnx
from jax import jit, random, tree
import jax.numpy as jnp
from jaxtyping import PyTree
from ml_collections import ConfigDict
import numpy as np
import optax
from optax.losses import squared_error
import pandas as pd

from amortized_omninomial import AmortizedOmninomialBelief
from math_utils import kl_div_dirichlet
from metrics import tree_perplexity
from tree_utils import (
    pytree_holdout_split,
    sample_dirichlet_pytree,
    subset_patients,
    tree_len,
)
from utils import (
    dataframe_to_pytree,
    join_column_level,
    next_batch,
    pytree_to_dataframe,
    split_column_level,
)


class FixedParameters(nnx.Module):
    """Per-patient logits of `q(h)`, initialized at zero."""

    def __init__(self, m_samples: int, d_out: int, rngs: nnx.Rngs):
        del rngs
        self.logits = nnx.Param(jnp.zeros((m_samples, d_out), dtype=jnp.float64))

    def __call__(self, x):
        return self.logits


class FlatTopLayer(nnx.Module):
    def __init__(self, a_0, n_components: int):
        self.a_0 = a_0
        self.ln_c_a = jnp.log(a_0)
        self.ln_c_b = 0.0
        self.ln_r_conc = jnp.zeros(n_components)

    def __call__(self, ln_h_conc, *, rngs: nnx.Rngs):
        α_ik = jnp.exp(ln_h_conc)
        n_components = ln_h_conc.shape[1]
        a_ik = jnp.ones_like(ln_h_conc) * self.a_0 / n_components
        return jnp.mean(kl_div_dirichlet(α_ik, a_ik))


def loss_fn(key, model, x_batch):
    return -model(x_batch, rngs=nnx.Rngs(key))


def assert_finite(model):
    _, state = nnx.split(model)
    all_finite = tree.all(tree.map(lambda x: jnp.isfinite(x).all(), state))
    if not all_finite:
        raise ValueError("NaN values encountered.")


def get_cluster_prior(n_extra_clusters: int = 0, pseudo_counts: float = 2.0):
    ASSETS = Path(__file__).parent.parent.parent / "assets"
    # Load and prepare prior presence probabilities from literature.
    prior_presence = pd.read_csv(
        ASSETS / "multimorbidity_prior_presence.tsv", sep="\t", index_col=[0, 1]
    ).transpose()
    prior_presence = join_column_level(prior_presence, level=0)
    prior_presence = prior_presence[sorted(prior_presence.columns)]

    # Create extra clusters: uniform prior with 3 expected diseases
    # (scaled from "Minimal chronic diseases" which has 0.5 expected)
    n_prior_clusters = len(prior_presence)
    n_clusters = n_prior_clusters + n_extra_clusters

    minimal_template = prior_presence.loc["Minimal chronic diseases"]
    scaled_template = minimal_template * 6  # Scales 0.5 to 3 expected diseases
    np.testing.assert_allclose(scaled_template.sum(), 3, atol=1e-6)

    first_extra_cluster_idx = n_prior_clusters + 1
    extra_clusters = pd.DataFrame(
        {
            f"$C_{k}$": scaled_template
            for k in range(first_extra_cluster_idx, n_clusters + 1)
        },
        index=prior_presence.columns,
    ).transpose()

    # Combine literature-based and extra clusters, then create binary prior structure
    prior_presence = pd.concat([prior_presence, extra_clusters], axis="rows")
    prior_absence = 1 - prior_presence

    # Structure: columns have two levels: condition name (outer) and 0/1 (inner)
    prior = pd.concat({"0": prior_absence, "1": prior_presence}, axis="columns")
    prior = prior.swaplevel(
        0, 1, axis="columns"
    )  # Swap to: condition (outer), 0/1 (inner)

    # Reorder columns to match training data and apply pseudo-count scaling
    prior *= pseudo_counts
    return prior.sort_index(axis="columns")


def literature_eta(
    schema, x_train, n_extra_clusters: int = 0, pseudo_counts: float = 2.0
):
    """Cluster-based Dirichlet prior `η` aligned to the training schema."""
    if isinstance(x_train, nnx.State):
        x_train = x_train.to_pure_dict()
    df_train = pytree_to_dataframe(x_train, schema)
    prior = get_cluster_prior(
        n_extra_clusters=n_extra_clusters, pseudo_counts=pseudo_counts
    )[df_train.columns]
    eta, schema_prior = dataframe_to_pytree(prior)
    assert tree.all(tree.map(lambda x, y: jnp.all(x == y), schema, schema_prior))
    return nnx.State(eta)


def load_dataset(data_dir: Path):
    df_train = pd.read_parquet(data_dir / "train.parquet")
    df_train = split_column_level(df_train, level=1)
    df_train = join_column_level(df_train, level=0)
    df_dev = pd.read_parquet(data_dir / "dev.parquet")
    df_dev = split_column_level(df_dev, level=1)
    df_dev = join_column_level(df_dev, level=0)

    X_train, schema = dataframe_to_pytree(df_train)
    X_dev, _ = dataframe_to_pytree(df_dev)

    assert tree.all(
        tree.map(lambda x: len(x) > 1, schema)
    ), "Some columns have only one value"

    return schema, nnx.State(X_train), nnx.State(X_dev)  # Immutable pytrees


def load_train_holdout_subset(
    data_dir: Path, *, seed: int, m_samples: int, test_size: float = 0.5
):
    """Load training data, keep `m_samples` patients, and split observations 1:1.

    The patient subset and the hold-out split are both derived from `seed`, so
    scripts that share these arguments compare the same arrays.

    Args:
        data_dir: Directory containing `train.parquet`.
        seed: Random seed for the patient subset and the hold-out split.
        m_samples: Number of patients to keep.
        test_size: Fraction of each patient's categorical observations in split B.

    Returns:
        schema, X_train_A, X_train_B. The split pytrees are nested dicts of arrays.
    """
    schema, x_train, _ = load_dataset(data_dir)
    key_subset, key_split = random.split(random.key(seed), 2)
    x_train_a, x_train_b = pytree_holdout_split(
        key_split, x_train.to_pure_dict(), test_size=test_size
    )
    x_train_a, x_train_b = subset_patients(
        key_subset, (x_train_a, x_train_b), m_samples
    )
    n_channels = len(tree.leaves(x_train_a))
    logging.info(
        f"Hold-out split: {tree_len(x_train_a)} patients, "
        f"{n_channels} Bernoulli channels."
    )
    return schema, x_train_a, x_train_b


def build_model(key, X_train, config: ConfigDict, prior_eta1=None):
    if prior_eta1 is None:
        prior_eta1 = config.ETA_1
    m_train = tree_len(X_train)
    return AmortizedOmninomialBelief(
        hidden_layers=config.NETWORK_SIZE,
        amortize_layers=config.AMORTIZE_NETWORK,
        dataset_size=m_train,
        rngs=nnx.Rngs(key),
        x_template=X_train,
        γ_0=config.GAMMA_0,
        η_1=prior_eta1,
        e_0=config.E_0,
        f_0=config.F_0,
        n_particles=config.N_PARTICLES,
    )


def build_unamortized(key, X_train: PyTree, config: ConfigDict, prior_eta1=None):
    """Shallow network with hyperprior on `h` and fixed per-patient logits."""
    m_train = tree_len(X_train)
    rngs = nnx.Rngs(key)
    # Change config to be single-layer.
    shallow_config = ConfigDict(config)
    shallow_config.update(NETWORK_SIZE=(config.NETWORK_SIZE[-1],))
    model = build_model(rngs.params(), X_train, shallow_config, prior_eta1=prior_eta1)
    model.amortiser = FixedParameters(m_train, sum(config.NETWORK_SIZE), rngs=rngs)
    return model


def build_flat_amortized(key, X_train: PyTree, config: ConfigDict, prior_eta1=None):
    """Shallow network without hyperprior, with amortizing inference network."""
    rngs = nnx.Rngs(key)
    shallow_config = ConfigDict(config)
    shallow_config.update(NETWORK_SIZE=(config.NETWORK_SIZE[-1],))
    model = build_model(rngs.params(), X_train, shallow_config, prior_eta1=prior_eta1)
    model.cap_layer = FlatTopLayer(
        a_0=config.E_0 / config.F_0, n_components=config.NETWORK_SIZE[-1]
    )
    return model


def build_flat_unamortized(
    key, X_train: PyTree, config: ConfigDict, prior_eta1=None
):
    """Shallow network without hyperprior and amortizer."""
    model = build_unamortized(key, X_train, config, prior_eta1=prior_eta1)
    model.cap_layer = FlatTopLayer(
        a_0=config.E_0 / config.F_0, n_components=config.NETWORK_SIZE[-1]
    )
    return model


def sample_posterior(key, model, x_train_a, S_posterior_samples: int):
    """Draw `(h^{(s)}, w^{(s)}) ~ q(h | X^A) q(w)`."""
    *_, ln_alpha = model._amortize(x_train_a)
    alpha = jnp.exp(ln_alpha)
    _, betas = model.bottom_layer()

    key_h, key_w = random.split(key)
    h_samples = random.dirichlet(
        key_h, alpha, shape=(S_posterior_samples, len(alpha))
    )
    w_samples = sample_dirichlet_pytree(key_w, betas, S_posterior_samples)
    return h_samples, w_samples


def train_model(key, model: nnx.Module, X_train, config: ConfigDict):
    """Train belief network on `X_train` with mini-batch Adam."""
    rngs = nnx.Rngs(key)

    optimizer = nnx.Optimizer(
        model, optax.adam(config.LEARNING_RATE), wrt=nnx.Param
    )
    metrics = nnx.MultiMetric(
        loss=nnx.metrics.Average("loss"), perplexity=nnx.metrics.Average("perplexity")
    )
    m_train = tree_len(X_train)
    batch_size = config.get("BATCH_SIZE", m_train)
    if isinstance(model.amortiser, FixedParameters) or batch_size is None:
        batch_size = m_train
    else:
        batch_size = min(m_train, batch_size)
    steps_per_epoch = m_train // batch_size

    eval_every = 10
    for step in range(config.NUM_EPOCHS):
        if isinstance(model.amortiser, FixedParameters):
            train_step(rngs(), model, X_train, optimizer, metrics)
            assert_finite(model)
        else:
            shuffled_indices = rngs.permutation(jnp.arange(m_train))
            for i in range(steps_per_epoch):
                x_batch = next_batch(i, shuffled_indices, batch_size, X_train)
                train_step(rngs(), model, x_batch, optimizer, metrics)
                assert_finite(model)

        if step % eval_every == 0:
            eval_step(rngs(), model, X_train, metrics)
            info = "; ".join(f"{m}={v:0.4f}" for m, v in metrics.compute().items())
            logging.info(f"Train ({step}/{config.NUM_EPOCHS}): {info}")
            metrics.reset()


@jit
def mse(y_true, y_pred):
    return squared_error(jnp.exp(y_true), jnp.exp(y_pred)).mean(axis=0).sum()


def train_student(
    key, student: nnx.Module, X_train, y_teacher, student_config: ConfigDict
):
    """Train inference network to predict labels learned by teacher."""
    rngs = nnx.Rngs(key)

    optimizer = nnx.Optimizer(
        student, optax.adam(learning_rate=student_config.LEARNING_RATE), wrt=nnx.Param
    )
    metrics = nnx.metrics.Average("loss")

    X_train_flat = tree.reduce_associative(
        lambda *x: jnp.concatenate(x, axis=1), X_train
    )
    m_train = len(X_train_flat)
    num_teach_epochs = student_config.NUM_EPOCHS
    steps_per_epoch = m_train // student_config.BATCH_SIZE

    for t in range(num_teach_epochs):
        shuffled_indices = rngs.permutation(jnp.arange(m_train))
        for i in range(steps_per_epoch):
            x_batch, y_batch = next_batch(
                i, shuffled_indices, student_config.BATCH_SIZE, X_train, y_teacher
            )
            loss = student_teacher_train_step(
                student, optimizer, x_batch, y_batch, metrics
            )
            assert_finite(student)

        mse_alpha = mse(y_teacher, student(X_train_flat))
        logging.info(
            f"Student epoch {t=}/{num_teach_epochs}: {loss=:0.4f} {mse_alpha=:0.4f}"
        )


@nnx.jit
def student_teacher_train_step(
    student: nnx.Module, optimizer, x_batch, y_true, metrics
):
    x_flat = tree.reduce_associative(lambda *x: jnp.concatenate(x, axis=1), x_batch)
    loss_fn = lambda model: squared_error(y_true, model(x_flat)).mean(axis=0).sum()
    loss, grads = nnx.value_and_grad(loss_fn)(student)
    optimizer.update(student, grads)
    metrics.update(loss=loss)
    return loss


@nnx.jit
def train_step(key, model, x_batch, optimizer, metrics: nnx.MultiMetric):
    loss, grads = nnx.value_and_grad(loss_fn, argnums=1)(key, model, x_batch)
    optimizer.update(model, grads)
    metrics.update(loss=loss, perplexity=jnp.array(()))


@nnx.jit
def eval_step(key, model, x_data, metrics):
    nelbo = loss_fn(key, model, x_data)
    probas = model.predict_proba(x_data)
    perplexity = tree_perplexity(x_data, probas)
    metrics.update(loss=nelbo, perplexity=perplexity)
