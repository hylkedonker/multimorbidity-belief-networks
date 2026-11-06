"""Scikit-learn style estimator for the amortized omninomial belief network."""

from pathlib import Path
import pickle

from absl import logging
from einops import rearrange
from flax import nnx
import jax
from jax import random, tree
import jax.numpy as jnp
from ml_collections import ConfigDict
import numpy as np
import optax
import orbax.checkpoint as ocp
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
import wandb

from omninomial_belief_net.amortized_omninomial import AmortizedOmninomialBelief
from omninomial_belief_net.metrics import (
    perplexity,
    predictive_log_likelihood,
)
from omninomial_belief_net.trainer import (
    assert_finite,
    eval_step,
    sample_posterior,
    train_step,
)
from omninomial_belief_net.tree_utils import sample_dirichlet_tree
from omninomial_belief_net.utils import (
    dataframe_to_pytree,
    next_batch,
    pytree_to_dataframe,
)


def _resolve_prng_key(random_state: int | jax.Array | None, fallback_seed: int) -> jax.Array:
    """Convert an integer seed, JAX key, or `None` into a JAX PRNG key."""
    if random_state is None:
        return random.key(fallback_seed)
    if isinstance(random_state, (int, np.integer)):
        return random.key(int(random_state))
    return random_state


class OmninomialBeliefNetwork(TransformerMixin, BaseEstimator):
    r"""Amortized omninomial belief network with a `scikit-learn` estimator interface.

    Models a collection of $F$ observed multinomial channels per patient using $K$
    latent multimorbidity profiles:
    $$
    \boldsymbol{r} \sim \operatorname{Dir}(\gamma_0 / K), \quad
    c \sim \operatorname{Gamma}(e_0, f_0), \quad
    \boldsymbol{h}_i \sim \operatorname{Dir}(c \boldsymbol{r}), \quad
    \boldsymbol{w}_{kf} \sim \operatorname{Dir}(\boldsymbol{\eta}_{kf}).
    $$

    The top-layer hyperprior parameters `e_0`, `f_0`, and `gamma_0` are specified per
    patient and scaled by the cohort size $m_{\text{train}}$ during `fit` so the prior
    carries a consistent number of pseudo-counts per patient across cohort sizes.
    """

    def __init__(
        self,
        n_components: int = 6,
        *,
        amortize_layers: tuple[int, ...] = (64, 64),
        prior: pd.DataFrame | float | tuple[float, ...] = 1.0,
        gamma_0: float | None = None,
        e_0: float | None = None,
        f_0: float = 1.0,
        n_particles: int = 32,
        n_posterior_samples: int = 32,
        learning_rate: float = 0.01,
        batch_size: int = 256,
        num_epochs: int = 400,
        random_state: int = 42,
    ):
        r"""Initialize the estimator.

        Args:
            n_components: Number of latent clusters $K$.
            amortize_layers: Hidden layer widths of the amortizing inference MLP.
            prior: Emission Dirichlet prior $\boldsymbol{\eta}_1$, either as a
                `pd.DataFrame` of shape `(n_components, n_features)` with a two-level
                `(channel, category)` column `MultiIndex`, or a scalar/tuple.
            gamma_0: Per-patient pseudo-counts for $\boldsymbol{r} \sim \operatorname{Dir}(\gamma_0 / K)$.
                Defaults to `float(n_components)`.
            e_0: Per-patient shape parameter for $c \sim \operatorname{Gamma}(e_0, f_0)$.
                Defaults to `float(n_components)`.
            f_0: Per-patient rate parameter for $c \sim \operatorname{Gamma}(e_0, f_0)$.
            n_particles: Number of Monte Carlo particles for the `CapLayer` KL estimate.
            n_posterior_samples: Number of Monte Carlo draws $S$ used in
                `predict_log_proba`, `predict_proba`, and `perplexity`.
            learning_rate: Learning rate for mini-batch Adam.
            batch_size: Mini-batch size for Adam optimization.
            num_epochs: Number of full passes over the training dataset.
            random_state: Integer seed for parameter initialization and mini-batching.
        """
        self.n_components = n_components
        self.amortize_layers = amortize_layers
        self.prior = prior
        self.gamma_0 = gamma_0
        self.e_0 = e_0
        self.f_0 = f_0
        self.n_particles = n_particles
        self.n_posterior_samples = n_posterior_samples
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.random_state = random_state

    @classmethod
    def from_config(
        cls,
        config: ConfigDict,
        *,
        prior: pd.DataFrame | float | tuple[float, ...] | None = None,
        random_state: int | None = None,
    ) -> "OmninomialBeliefNetwork":
        """Construct an `OmninomialBeliefNetwork` from an `ml_collections.ConfigDict`.

        Args:
            config: Training configuration dictionary.
            prior: Optional emission prior DataFrame or scalar/tuple overriding `config.ETA_1`.
            random_state: Optional seed overriding `config.SEED`.

        Returns:
            Configured `OmninomialBeliefNetwork` instance.
        """
        hidden_layers = tuple(config.NETWORK_SIZE)
        assert len(hidden_layers) == 1, "OmninomialBeliefNetwork expects a single latent layer."
        return cls(
            n_components=hidden_layers[-1],
            amortize_layers=tuple(config.AMORTIZE_NETWORK),
            prior=config.ETA_1 if prior is None else prior,
            gamma_0=float(config.GAMMA_0),
            e_0=float(config.E_0),
            f_0=float(config.F_0),
            n_particles=int(config.N_PARTICLES),
            n_posterior_samples=int(config.get("S_POSTERIOR_SAMPLES", 32)),
            learning_rate=float(config.LEARNING_RATE),
            batch_size=int(config.BATCH_SIZE),
            num_epochs=int(config.NUM_EPOCHS),
            random_state=int(config.get("SEED", 42) if random_state is None else random_state),
        )

    @staticmethod
    def _assert_two_level_columns(dataframe: pd.DataFrame, name: str) -> None:
        """Assert that `dataframe` has a two-level `(channel, category)` column `MultiIndex`."""
        assert isinstance(dataframe, pd.DataFrame), f"{name} must be a pandas DataFrame."
        assert isinstance(
            dataframe.columns, pd.MultiIndex
        ) and dataframe.columns.nlevels == 2, (
            f"{name} must have a two-level (channel, category) column MultiIndex."
        )

    def _prepare_prior(self, columns: pd.MultiIndex, schema: dict):
        """Validate `self.prior` against `columns` and return `(eta, cluster_names)`."""
        if isinstance(self.prior, pd.DataFrame):
            self._assert_two_level_columns(self.prior, "prior")
            assert len(self.prior) == self.n_components, (
                f"Prior DataFrame has {len(self.prior)} rows (clusters), "
                f"expected n_components={self.n_components}."
            )
            assert columns.equals(self.prior.columns), (
                "X.columns and prior.columns must have identical (channel, category) MultiIndex entries."
            )
            eta_dict, schema_prior = dataframe_to_pytree(self.prior)
            assert tree.all(
                tree.map(lambda a, b: jnp.all(a == b), schema, schema_prior)
            ), "Prior schema does not match training data schema."
            return nnx.State(eta_dict), pd.Index(self.prior.index, name="topic")

        assert isinstance(self.prior, (int, float, tuple)), (
            f"Unsupported prior type: {type(self.prior)}."
        )
        cluster_names = pd.Index(
            [f"$C_{k}$" for k in range(1, self.n_components + 1)], name="topic"
        )
        return self.prior, cluster_names

    def _dataframe_to_state(self, X: pd.DataFrame) -> nnx.State:
        """Validate `X` against fitted features and convert to an `nnx.State` PyTree."""
        self._assert_two_level_columns(X, "X")
        assert X.columns.equals(self.feature_names_in_), (
            "Input DataFrame columns do not match fitted feature_names_in_."
        )
        x_dict, _ = dataframe_to_pytree(X)
        return nnx.State(x_dict)

    def _compute_components_df(self) -> pd.DataFrame:
        r"""Compute posterior mean emission probabilities $\mathbb{E}_q[\boldsymbol{w}_{kf}]$."""
        _, betas = self.model_.bottom_layer()
        if isinstance(betas, nnx.State):
            betas = betas.to_pure_dict()
        weights_avg = tree.map(
            lambda b: np.asarray(b / jnp.sum(b, axis=-1, keepdims=True)), betas
        )
        df_components = pytree_to_dataframe(weights_avg, self.schema_)
        df_components.index = self.cluster_names_
        return df_components

    def fit(
        self,
        X: pd.DataFrame,
        y: None = None,
        *,
        eval_set: pd.DataFrame | None = None,
        log_wandb: bool = False,
    ) -> "OmninomialBeliefNetwork":
        """Fit the amortized belief network on patient count DataFrame `X`.

        Args:
            X: Training DataFrame of shape `(m_train, n_features)` with a two-level
                `(channel, category)` column `MultiIndex`.
            y: Ignored; present for `scikit-learn` API compatibility.
            eval_set: Optional development DataFrame evaluated at the end of each epoch.
            log_wandb: Whether to send per-epoch train/dev metrics to Weights & Biases.

        Returns:
            Fitted `OmninomialBeliefNetwork` instance (`self`).
        """
        del y
        self._assert_two_level_columns(X, "X")
        x_train_dict, schema = dataframe_to_pytree(X)
        assert tree.all(
            tree.map(lambda s: len(s) > 1, schema)
        ), "Some columns have only one category."

        eta, cluster_names = self._prepare_prior(X.columns, schema)
        x_train = nnx.State(x_train_dict)
        m_train = len(X)
        assert m_train > 0

        self.schema_ = schema
        self.feature_names_in_ = X.columns
        self.n_features_in_ = X.shape[1]
        self.n_samples_in_ = m_train
        self.cluster_names_ = cluster_names

        x_dev = self._dataframe_to_state(eval_set) if eval_set is not None else None

        e_0_per_patient = (
            float(self.n_components) if self.e_0 is None else float(self.e_0)
        )
        gamma_0_per_patient = (
            float(self.n_components) if self.gamma_0 is None else float(self.gamma_0)
        )
        self.e_0_scaled_ = m_train * e_0_per_patient
        self.f_0_scaled_ = m_train * float(self.f_0)
        self.gamma_0_scaled_ = m_train * gamma_0_per_patient

        rngs = nnx.Rngs(self.random_state)
        self.model_ = AmortizedOmninomialBelief(
            hidden_layers=(self.n_components,),
            amortize_layers=tuple(self.amortize_layers),
            dataset_size=m_train,
            rngs=nnx.Rngs(rngs.params()),
            x_template=x_train,
            γ_0=self.gamma_0_scaled_,
            η_1=eta,
            e_0=self.e_0_scaled_,
            f_0=self.f_0_scaled_,
            n_particles=self.n_particles,
        )

        optimizer = nnx.Optimizer(
            self.model_, optax.adam(self.learning_rate), wrt=nnx.Param
        )
        metrics = nnx.MultiMetric(
            loss=nnx.metrics.Average("loss"),
            perplexity=nnx.metrics.Average("perplexity"),
        )

        batch_size = min(m_train, self.batch_size)
        steps_per_epoch = m_train // batch_size
        assert steps_per_epoch > 0

        logging.info("Start training amortized CapLayer model on dataset.")
        for t in range(self.num_epochs):
            shuffled_indices = rngs.permutation(jnp.arange(m_train))
            for i in range(steps_per_epoch):
                x_batch = next_batch(i, shuffled_indices, batch_size, x_train)
                train_step(rngs(), self.model_, x_batch, optimizer, metrics)
                assert_finite(self.model_)
                step = t * steps_per_epoch + i

            wandb_metrics = {}
            metrics.reset()
            eval_step(rngs(), self.model_, x_train, metrics)
            for metric, value in metrics.compute().items():
                wandb_metrics[f"train/{metric}"] = value
            info = "; ".join(f"{m}: {v:.4f}" for m, v in wandb_metrics.items())
            logging.info(f"Train (epoch {t}): {info}")
            metrics.reset()

            if x_dev is not None:
                eval_step(rngs(), self.model_, x_dev, metrics)
                for metric, value in metrics.compute().items():
                    wandb_metrics[f"dev/{metric}"] = value
                info = "; ".join(f"{m}: {v:.4f}" for m, v in wandb_metrics.items())
                logging.info(f"Dev (epoch {t}): {info}")
                metrics.reset()

            if log_wandb:
                wandb.log(wandb_metrics, step=step)

        logging.info("Finished training!")
        self.components_ = self._compute_components_df()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        r"""Infer posterior mean patient cluster mixtures $\mathbb{E}_q[\boldsymbol{h}_i]$.

        Args:
            X: Patient count DataFrame of shape `(m_samples, n_features)`.

        Returns:
            DataFrame of shape `(m_samples, n_components)` with patient index `X.index`
            and cluster columns `self.cluster_names_`.
        """
        check_is_fitted(self, "model_")
        x_data = self._dataframe_to_state(X)
        h_avg = np.asarray(self.model_.transform(x_data))
        return pd.DataFrame(h_avg, index=X.index, columns=self.cluster_names_)

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Assign each patient in `X` to their highest-probability cluster profile.

        Args:
            X: Patient count DataFrame of shape `(m_samples, n_features)`.

        Returns:
            Series of cluster labels indexed by `X.index`.
        """
        return self.transform(X).idxmax(axis="columns").rename("cluster")

    def predict_log_proba(
        self,
        X: pd.DataFrame,
        *,
        random_state: int | jax.Array | None = None,
    ) -> pd.Series:
        r"""Compute per-patient posterior predictive log-probabilities via $\operatorname{logsumexp}$.

        Multiplies all multinomial channels within each posterior draw before taking the
        Monte Carlo average:
        $$
        \ln p(\boldsymbol{x}_i) = \operatorname{logsumexp}_{s=1}^S \left(
            \sum_{f=1}^F \sum_{j=1}^{J_f} x_{ifj} \ln \sum_{k=1}^K h_{ik}^{(s)} w_{kfj}^{(s)}
        \right) - \ln S.
        $$

        Args:
            X: Patient count DataFrame of shape `(m_samples, n_features)`.
            random_state: Optional PRNG seed or key for posterior sampling.

        Returns:
            Series of log-probabilities $\ln p(\boldsymbol{x}_i)$ indexed by `X.index`.
        """
        check_is_fitted(self, "model_")
        x_data = self._dataframe_to_state(X)
        key = _resolve_prng_key(random_state, self.random_state)
        h_samples, w_samples = sample_posterior(
            key, self.model_, x_data, self.n_posterior_samples
        )
        log_probs = predictive_log_likelihood(x_data, h_samples, w_samples)
        return pd.Series(np.asarray(log_probs), index=X.index, name="log_proba")

    def predict_proba(
        self,
        X: pd.DataFrame,
        *,
        random_state: int | jax.Array | None = None,
    ) -> pd.Series:
        r"""Compute per-patient posterior predictive probabilities $p(\boldsymbol{x}_i)$.

        Args:
            X: Patient count DataFrame of shape `(m_samples, n_features)`.
            random_state: Optional PRNG seed or key for posterior sampling.

        Returns:
            Series of probabilities $p(\boldsymbol{x}_i) = \exp(\ln p(\boldsymbol{x}_i))$
            indexed by `X.index`.
        """
        return np.exp(
            self.predict_log_proba(X, random_state=random_state)
        ).rename("proba")

    def perplexity(
        self,
        X: pd.DataFrame,
        *,
        random_state: int | jax.Array | None = None,
    ) -> float:
        r"""Compute posterior predictive perplexity over `X`.

        $$
        \mathcal{L}(X) = \exp\left(
            -\frac{\sum_{i=1}^m \ln p(\boldsymbol{x}_i)}{\sum_{i,f,j} x_{ifj}}
        \right)
        $$

        Args:
            X: Patient count DataFrame of shape `(m_samples, n_features)`.
            random_state: Optional PRNG seed or key for posterior sampling.

        Returns:
            Dataset perplexity (ranging from $1$ to $\infty$).
        """
        proba = self.predict_proba(X, random_state=random_state)
        return float(perplexity(X, proba))

    def score(
        self,
        X: pd.DataFrame,
        y: None = None,
        *,
        random_state: int | jax.Array | None = None,
    ) -> float:
        """Compute the per-patient Evidence Lower Bound (ELBO) on `X`.

        Args:
            X: Patient count DataFrame of shape `(m_samples, n_features)`.
            y: Ignored; present for `scikit-learn` API compatibility.
            random_state: Optional PRNG seed or key for the `CapLayer` Monte Carlo estimate.

        Returns:
            Per-patient ELBO (higher is better).
        """
        del y
        check_is_fitted(self, "model_")
        x_data = self._dataframe_to_state(X)
        key = _resolve_prng_key(random_state, self.random_state)
        return float(self.model_(x_data, rngs=nnx.Rngs(key)))

    def sample_profiles(
        self,
        n_samples: int = 4_096,
        *,
        random_state: int | jax.Array | None = None,
    ) -> pd.DataFrame:
        r"""Sample cluster emission profiles $\boldsymbol{w}^{(s)} \sim q(\boldsymbol{w})$ from the posterior.

        Args:
            n_samples: Number of Dirichlet posterior draws per cluster.
            random_state: Optional PRNG seed or key for sampling.

        Returns:
            DataFrame of posterior draws with `MultiIndex` `("draw", "topic")` and
            columns matching `self.feature_names_in_`.
        """
        check_is_fitted(self, "model_")
        key = _resolve_prng_key(random_state, self.random_state)
        _, betas = self.model_.bottom_layer()
        if isinstance(betas, nnx.State):
            betas = betas.to_pure_dict()
        betas = tree.map(jnp.float64, betas)
        weight_tree = sample_dirichlet_tree(
            key, betas, shape=(n_samples, self.n_components)
        )
        weight_flat = tree.map(
            lambda x: rearrange(x, "s k j -> (s k) j"), weight_tree
        )
        weight_df = pytree_to_dataframe(weight_flat, self.schema_)
        weight_df.index = pd.MultiIndex.from_product(
            [range(1, 1 + n_samples), self.cluster_names_], names=["draw", "topic"]
        )
        return weight_df

    def save(self, path: str | Path) -> Path:
        """Save the fitted estimator and its Orbax model state to `path`.

        Args:
            path: Target directory path for the checkpoint.

        Returns:
            Resolved `Path` to the saved checkpoint directory.
        """
        check_is_fitted(self, "model_")
        checkpoint_dir = Path(path).absolute()
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        metadata = {
            "init_params": self.get_params(deep=False),
            "feature_names_in_": self.feature_names_in_,
            "n_features_in_": self.n_features_in_,
            "n_samples_in_": self.n_samples_in_,
            "cluster_names_": self.cluster_names_,
            "e_0_scaled_": self.e_0_scaled_,
            "f_0_scaled_": self.f_0_scaled_,
            "gamma_0_scaled_": self.gamma_0_scaled_,
        }
        with open(checkpoint_dir / "metadata.pkl", "wb") as f:
            pickle.dump(metadata, f)

        state_dir = checkpoint_dir / "state"
        checkpointer = ocp.StandardCheckpointer()
        _, state = nnx.split(self.model_)
        checkpointer.save(str(state_dir), state, force=True)
        checkpointer.wait_until_finished()
        return checkpoint_dir

    @classmethod
    def load(cls, path: str | Path) -> "OmninomialBeliefNetwork":
        """Restore a fitted `OmninomialBeliefNetwork` from `path`.

        Args:
            path: Directory path previously written by `save`.

        Returns:
            Restored `OmninomialBeliefNetwork` ready for inference.
        """
        checkpoint_dir = Path(path).absolute()
        with open(checkpoint_dir / "metadata.pkl", "rb") as f:
            metadata = pickle.load(f)

        estimator = cls(**metadata["init_params"])
        estimator.feature_names_in_ = metadata["feature_names_in_"]
        estimator.n_features_in_ = metadata["n_features_in_"]
        estimator.n_samples_in_ = metadata["n_samples_in_"]
        estimator.cluster_names_ = metadata["cluster_names_"]
        estimator.e_0_scaled_ = metadata["e_0_scaled_"]
        estimator.f_0_scaled_ = metadata["f_0_scaled_"]
        estimator.gamma_0_scaled_ = metadata["gamma_0_scaled_"]

        dummy_df = pd.DataFrame(
            np.ones((1, estimator.n_features_in_), dtype=np.float64),
            columns=estimator.feature_names_in_,
        )
        x_dummy_dict, schema = dataframe_to_pytree(dummy_df)
        estimator.schema_ = schema
        eta, _ = estimator._prepare_prior(estimator.feature_names_in_, schema)

        rngs = nnx.Rngs(estimator.random_state)
        model_template = AmortizedOmninomialBelief(
            hidden_layers=(estimator.n_components,),
            amortize_layers=tuple(estimator.amortize_layers),
            dataset_size=estimator.n_samples_in_,
            rngs=nnx.Rngs(rngs.params()),
            x_template=nnx.State(x_dummy_dict),
            γ_0=estimator.gamma_0_scaled_,
            η_1=eta,
            e_0=estimator.e_0_scaled_,
            f_0=estimator.f_0_scaled_,
            n_particles=estimator.n_particles,
        )
        graphdef, template = nnx.split(model_template)
        checkpointer = ocp.StandardCheckpointer()
        state = checkpointer.restore(str(checkpoint_dir / "state"), template)
        estimator.model_ = nnx.merge(graphdef, state)
        estimator.components_ = estimator._compute_components_df()
        return estimator
