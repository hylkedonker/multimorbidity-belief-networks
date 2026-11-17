from flax import nnx
from jax import random, tree, vmap
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from jaxtyping import Array, Float, PyTree
import numpy as np
import pandas as pd

from omninomial_belief_net.tree_utils import sum_leaves


def perplexity(X, probs=None, *, ln_probs=None):
    r"""Per-observation perplexity over a dataset.

    $$
    \mathcal{L} = \exp\left(-\frac{\sum_{i=1}^m \ln p(\boldsymbol{x}_i)}{\sum_{i,f,j} x_{ifj}}\right)
    $$

    Args:
        X: The observed counts (a matrix or DataFrame of shape `(m, n)`).
        probs: Per-patient profile probabilities $p(\boldsymbol{x}_i)$ of shape `(m,)`
            (or per-category probabilities of shape `(m, n)`). Mutually exclusive with
            `ln_probs`.
        ln_probs: Per-patient log-probabilities $\ln p(\boldsymbol{x}_i)$ of shape `(m,)`.
            Mutually exclusive with `probs`.

    Returns:
        The perplexity over the dataset (a scalar), ranging from 1 (best) to infinity,
        with a perplexity equal to `n` corresponding to a uniform distribution.
    """
    assert (probs is None) != (ln_probs is None), (
        "Provide exactly one of `probs` or `ln_probs`."
    )
    target = ln_probs if ln_probs is not None else probs
    if isinstance(X, pd.DataFrame) and isinstance(target, pd.Series):
        assert X.index.equals(target.index), (
            "X and probability series must have matching indices."
        )

    x_arr = jnp.asarray(X)
    n_total = jnp.sum(x_arr)
    assert n_total > 0, "Total count must be positive."
    row_counts = jnp.sum(x_arr, axis=-1)

    if ln_probs is not None:
        ln_p = jnp.asarray(ln_probs)
        assert ln_p.ndim == 1 and len(x_arr) == len(ln_p)
        ln_p = jnp.where(jnp.isneginf(ln_p) & (row_counts == 0.0), 0.0, ln_p)
        ll = jnp.sum(ln_p)
    else:
        p_arr = jnp.asarray(probs)
        if p_arr.ndim == 1:
            assert len(x_arr) == len(p_arr)
            ln_p = jnp.log(p_arr)
            ln_p = jnp.where(jnp.isneginf(ln_p) & (row_counts == 0.0), 0.0, ln_p)
            ll = jnp.sum(ln_p)
        else:
            ll = _categorical_log_likelihood(x_arr, p_arr)
    return jnp.exp(-ll / n_total)


def tree_perplexity(X: PyTree, probs: PyTree) -> Float[Array, ""]:
    """Compute perplexity over tree with categorical leaves.

    Returns:
        The perplexity over the dataset (a scalar), ranging from 1 (best) to infinity,
        with a perplexity equal to `n` corresponding to a uniform distribution.
    """
    ln_likelihood_tree = tree.map(_categorical_log_likelihood, X, probs)
    n_total = sum_leaves(tree.map(jnp.sum, X))
    ln_likelihood = sum_leaves(ln_likelihood_tree)
    return jnp.exp(-ln_likelihood / n_total)


def _categorical_log_likelihood(X, probs):
    r"""Total log likelihood.

    Args:
        X: The word counts (a matrix of shape `(m, n)`).
        probs: The probability of each word (a matrix of shape `(m, n)`).
    """
    ln_probs = jnp.log(probs)
    # Make sure we don't end up with nan because -inf * 0 = nan.
    ln_probs = jnp.where(jnp.isneginf(ln_probs) & (X == 0.0), 0.0, ln_probs)
    ln_likel = X * ln_probs
    return jnp.sum(ln_likel)


def _profile_log_likelihood(x: PyTree, h: Array, w: PyTree) -> Array:
    """Per-patient log-likelihood `ln Π_f (h_i w_f)_{x_if}` for one draw `(h, w)`."""

    def channel_log_lik(xj, wj):
        ln_probs = jnp.log(h @ wj)
        ln_probs = jnp.where(jnp.isneginf(ln_probs) & (xj == 0.0), 0.0, ln_probs)
        return jnp.sum(xj * ln_probs, axis=-1)

    return sum_leaves(tree.map(channel_log_lik, x, w))


def predictive_log_likelihood(
    x: PyTree, h_samples: Array, w_samples: PyTree
) -> Float[Array, "b"]:
    """Per-patient posterior predictive log-probability `ln (1/S Σ_s L_i^{(s)})`."""
    if isinstance(x, nnx.State):
        x = x.to_pure_dict()
    if isinstance(w_samples, nnx.State):
        w_samples = w_samples.to_pure_dict()
    S = len(h_samples)
    ln_lik_draws = vmap(lambda h, w: _profile_log_likelihood(x, h, w))(
        h_samples, w_samples
    )
    return logsumexp(ln_lik_draws, axis=0) - jnp.log(S)


def predictive_perplexity(
    x: PyTree, h_samples: Array, w_samples: PyTree
) -> Float[Array, ""]:
    """Posterior predictive perplexity `exp(-Σ_i ln (1/S Σ_s L_i^{(s)}) / N)`."""
    if isinstance(x, nnx.State):
        x = x.to_pure_dict()
    ln_pred = predictive_log_likelihood(x, h_samples, w_samples)
    n_total = sum_leaves(tree.map(jnp.sum, x))
    return jnp.exp(-jnp.sum(ln_pred) / n_total)


def unpaired_permutation_test_perplexity(
    X_1,
    probs_1,
    X_2,
    probs_2,
    *,
    from_ln_probs: bool = False,
    alternative: str = "two-sided",
    n_iterations: int = 2_000,
    random_state: int | np.integer | Array = 42,
) -> float:
    r"""Unpaired permutation test comparing perplexity between two patient groups.

    Null hypothesis $H_0$: perplexity does not differ between group 1 and group 2.

    Args:
        X_1: Count DataFrame or 2D array for group 1.
        probs_1: Per-patient probabilities or log-probabilities for group 1.
        X_2: Count DataFrame or 2D array for group 2.
        probs_2: Per-patient probabilities or log-probabilities for group 2.
        from_ln_probs: Whether `probs_1` and `probs_2` are already log-probabilities
            $\ln p(\boldsymbol{x}_i)$ rather than probabilities $p(\boldsymbol{x}_i)$.
        alternative: `"less"`, `"greater"`, or `"two-sided"`.
        n_iterations: Number of random permutations.
        random_state: Integer seed or JAX PRNG key.

    Returns:
        Two-sided or one-sided permutation p-value.
    """
    assert random_state is not None, "random_state must be provided."
    key = (
        random.key(int(random_state))
        if isinstance(random_state, (int, np.integer))
        else random_state
    )
    if isinstance(X_1, pd.DataFrame) and isinstance(probs_1, pd.Series):
        assert X_1.index.equals(probs_1.index), (
            "X_1 and probs_1 must have matching indices."
        )
    if isinstance(X_2, pd.DataFrame) and isinstance(probs_2, pd.Series):
        assert X_2.index.equals(probs_2.index), (
            "X_2 and probs_2 must have matching indices."
        )

    counts_1 = jnp.sum(jnp.asarray(X_1), axis=-1)
    counts_2 = jnp.sum(jnp.asarray(X_2), axis=-1)
    p_1 = jnp.asarray(probs_1)
    p_2 = jnp.asarray(probs_2)
    assert p_1.ndim == 1 and p_2.ndim == 1, "Expected 1D per-patient values."
    assert len(counts_1) == len(p_1)
    assert len(counts_2) == len(p_2)
    assert jnp.sum(counts_1) > 0 and jnp.sum(counts_2) > 0

    if from_ln_probs:
        assert jnp.all(p_1 <= 0.0) and jnp.all(p_2 <= 0.0)
        ln_p_1, ln_p_2 = p_1, p_2
    else:
        assert jnp.all((p_1 >= 0.0) & (p_1 <= 1.0))
        assert jnp.all((p_2 >= 0.0) & (p_2 <= 1.0))
        ln_p_1 = jnp.log(p_1)
        ln_p_2 = jnp.log(p_2)

    ln_p_1 = jnp.where(jnp.isneginf(ln_p_1) & (counts_1 == 0.0), 0.0, ln_p_1)
    ln_p_2 = jnp.where(jnp.isneginf(ln_p_2) & (counts_2 == 0.0), 0.0, ln_p_2)
    assert jnp.all(jnp.isfinite(ln_p_1)) and jnp.all(jnp.isfinite(ln_p_2)), (
        "Non-finite log-probabilities encountered (check for probability underflow)."
    )

    n_1 = len(ln_p_1)
    n_2 = len(ln_p_2)
    counts_pool = jnp.concatenate([counts_1, counts_2], axis=0)
    ln_p_pool = jnp.concatenate([ln_p_1, ln_p_2], axis=0)

    def _diff(c1, l1, c2, l2):
        pp1 = jnp.exp(-jnp.sum(l1) / jnp.sum(c1))
        pp2 = jnp.exp(-jnp.sum(l2) / jnp.sum(c2))
        return pp1 - pp2

    observed_diff = _diff(counts_1, ln_p_1, counts_2, ln_p_2)

    keys = random.split(key, n_iterations)

    def _perm_diff(subkey):
        perm = random.permutation(subkey, n_1 + n_2)
        idx1, idx2 = perm[:n_1], perm[n_1:]
        return _diff(
            counts_pool[idx1], ln_p_pool[idx1], counts_pool[idx2], ln_p_pool[idx2]
        )

    permuted_diffs = vmap(_perm_diff)(keys)
    if alternative == "greater":
        p_val = jnp.mean(permuted_diffs >= observed_diff)
    elif alternative == "less":
        p_val = jnp.mean(permuted_diffs <= observed_diff)
    elif alternative == "two-sided":
        p_val = jnp.mean(jnp.abs(permuted_diffs) >= jnp.abs(observed_diff))
    else:
        raise ValueError(f"Unknown alternative: {alternative}")
    return float(p_val)
