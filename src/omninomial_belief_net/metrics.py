from jax import tree, vmap
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from jaxtyping import Array, Float, PyTree

from omninomial_belief_net.tree_utils import sum_leaves


def perplexity(X, probs):
    r"""Per-observation perplexity over a dataset.

    $$
    \mathcal{L} = \exp\left(-\frac{\sum_{i=1}^m \ln p(\boldsymbol{x}_i)}{\sum_{i,f,j} x_{ifj}}\right)
    $$

    Args:
        X: The observed counts (a matrix or DataFrame of shape `(m, n)`).
        probs: Per-patient profile probabilities $p(\boldsymbol{x}_i)$ of shape `(m,)`
            (or per-category probabilities of shape `(m, n)`).

    Returns:
        The perplexity over the dataset (a scalar), ranging from 1 (best) to infinity,
        with a perplexity equal to `n` corresponding to a uniform distribution.
    """
    x_arr = jnp.asarray(X)
    p_arr = jnp.asarray(probs)
    n_total = jnp.sum(x_arr)
    if p_arr.ndim == 1:
        ll = jnp.sum(jnp.log(p_arr))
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
    log_probs = jnp.log(probs)
    # Make sure we don't end up with nan because -inf * 0 = nan.
    log_probs = jnp.where(jnp.isneginf(log_probs) & (X == 0.0), 0.0, log_probs)
    log_likel = X * log_probs
    return jnp.sum(log_likel)


def _profile_log_likelihood(x: PyTree, h: Array, w: PyTree) -> Array:
    """Per-patient log-likelihood `ln Π_f (h_i w_f)_{x_if}` for one draw `(h, w)`."""

    def channel_log_lik(xj, wj):
        log_probs = jnp.log(h @ wj)
        log_probs = jnp.where(jnp.isneginf(log_probs) & (xj == 0.0), 0.0, log_probs)
        return jnp.sum(xj * log_probs, axis=-1)

    return sum_leaves(tree.map(channel_log_lik, x, w))


def predictive_log_likelihood(
    x: PyTree, h_samples: Array, w_samples: PyTree
) -> Float[Array, "b"]:
    """Per-patient posterior predictive log-probability `ln (1/S Σ_s L_i^{(s)})`."""
    S = len(h_samples)
    log_lik_draws = vmap(lambda h, w: _profile_log_likelihood(x, h, w))(
        h_samples, w_samples
    )
    return logsumexp(log_lik_draws, axis=0) - jnp.log(S)


def predictive_perplexity(
    x: PyTree, h_samples: Array, w_samples: PyTree
) -> Float[Array, ""]:
    """Posterior predictive perplexity `exp(-Σ_i ln (1/S Σ_s L_i^{(s)}) / N)`."""
    log_pred = predictive_log_likelihood(x, h_samples, w_samples)
    n_total = sum_leaves(tree.map(jnp.sum, x))
    return jnp.exp(-jnp.sum(log_pred) / n_total)


def unpaired_permutation_test_perplexity(
    X_1,
    proba_1,
    X_2,
    proba_2,
    *,
    alternative: str = "two-sided",
    n_iterations: int = 2_000,
    random_state: int = 42,
) -> float:
    """Unpaired permutation test comparing perplexity between two patient groups.

    Null hypothesis $H_0$: perplexity does not differ between group 1 and group 2.

    Args:
        X_1: Count DataFrame or 2D array for group 1.
        proba_1: Per-patient profile probabilities for group 1.
        X_2: Count DataFrame or 2D array for group 2.
        proba_2: Per-patient profile probabilities for group 2.
        alternative: `"less"`, `"greater"`, or `"two-sided"`.
        n_iterations: Number of random permutations.
        random_state: Integer seed or JAX PRNG key.

    Returns:
        Two-sided or one-sided permutation p-value.
    """
    from jax import random

    key = (
        random.key(random_state)
        if isinstance(random_state, int)
        else random_state
    )
    counts_1 = jnp.sum(jnp.asarray(X_1), axis=-1)
    counts_2 = jnp.sum(jnp.asarray(X_2), axis=-1)
    lp_1 = jnp.log(jnp.asarray(proba_1))
    lp_2 = jnp.log(jnp.asarray(proba_2))
    assert len(counts_1) == len(lp_1)
    assert len(counts_2) == len(lp_2)

    n_1 = len(lp_1)
    n_2 = len(lp_2)
    counts_pool = jnp.concatenate([counts_1, counts_2], axis=0)
    lp_pool = jnp.concatenate([lp_1, lp_2], axis=0)

    def _diff(c1, l1, c2, l2):
        pp1 = jnp.exp(-jnp.sum(l1) / jnp.sum(c1))
        pp2 = jnp.exp(-jnp.sum(l2) / jnp.sum(c2))
        return pp1 - pp2

    observed_diff = _diff(counts_1, lp_1, counts_2, lp_2)

    keys = random.split(key, n_iterations)

    def _perm_diff(subkey):
        perm = random.permutation(subkey, n_1 + n_2)
        idx1, idx2 = perm[:n_1], perm[n_1:]
        return _diff(
            counts_pool[idx1], lp_pool[idx1], counts_pool[idx2], lp_pool[idx2]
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
