from jax import tree, vmap
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from jaxtyping import Float, Array, PyTree

from tree_utils import sum_leaves


def perplexity(X, probs):
    r"""Per word perplexity.

    $$
    \mathcal{L} = \exp\left(-\frac{1}{m}\sum_{i=1}^m  \sum_{j=1}^n \frac{x_{ij}
    \log p_{ij}}{\sum_{j=1}^n x_{ij}}\right)
    $$

    Args:
        X: The word counts (a matrix of shape `(m, n)`).
        probs: The probability of each word (a matrix of shape `(m, n)`).

    Returns:
        The perplexity over the dataset (a scalar), ranging from 1 (best) to infinity,
        with a perplexity equal to `n` corresponding to a uniform distribution.
    """
    ll = _categorical_log_likelihood(X, probs)
    return jnp.exp(-ll)


def tree_perplexity(X: PyTree, probs: PyTree) -> Float[Array, ""]:
    """Computer perplexity over tree with categorical leafs.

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


def predictive_perplexity(
    x: PyTree, h_samples: Array, w_samples: PyTree
) -> Float[Array, ""]:
    """Posterior predictive perplexity `exp(-Σ_i ln (1/S Σ_s L_i^{(s)}) / N)`."""
    S = len(h_samples)
    log_lik_draws = vmap(lambda h, w: _profile_log_likelihood(x, h, w))(
        h_samples, w_samples
    )
    log_pred = logsumexp(log_lik_draws, axis=0) - jnp.log(S)
    n_total = sum_leaves(tree.map(jnp.sum, x))
    return jnp.exp(-jnp.sum(log_pred) / n_total)

