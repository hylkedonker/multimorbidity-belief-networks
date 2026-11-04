import operator

from flax.traverse_util import flatten_dict, unflatten_dict
import jax
from jax import random, tree
import jax.numpy as jnp
from jaxtyping import Array, PyTree, Shaped
from statkit.dataset import split_multinomial_dataset

from defaults import default_initializer


def tree_len(pytree, verify: bool = True) -> int:
    """Batch dimension of leaves in PyTree."""
    m_tree = tree.map(lambda x: x.shape[0], pytree)
    m_leaves, _ = tree.flatten(m_tree)
    m_samples = m_leaves[0]
    if verify:
        assert all(m == m_samples for m in m_leaves)
    return m_samples


def tree_sum(
    x: PyTree[Shaped[Array, "..."], "T"], *args, **kwargs
) -> PyTree[Shaped[Array, "..."], "T"]:
    """Apply sum to each leaf in PyTree."""
    return tree.map(lambda x: jnp.sum(x, *args, **kwargs), x)


def tree_mean(
    x: PyTree[Shaped[Array, "..."], "T"], *args, **kwargs
) -> PyTree[Shaped[Array, "..."], "T"]:
    """For each leaf in the pytree, compute mean."""
    return tree.map(lambda x: jnp.mean(x, *args, **kwargs), x)


def tree_exp(
    x: PyTree[Shaped[Array, "..."], "T"], *args, **kwargs
) -> PyTree[Shaped[Array, "..."], "T"]:
    """For each leaf in the pytree, exponentiate."""
    return tree.map(lambda x: jnp.exp(x, *args, **kwargs), x)


def tree_full_like(
    x: PyTree[Shaped[Array, "..."], "T"], fill_value: float
) -> PyTree[Shaped[Array, "..."], "T"]:
    """For each leaf in the pytree, fill with a constant."""
    return tree.map(lambda x: jnp.full_like(x, fill_value), x)


def sum_leaves(x: PyTree) -> jax.Array:
    """Sum over the leaves of a PyTree."""
    return tree.reduce_associative(operator.add, x)


def default_init_pytree(key, template: PyTree, dtype=float) -> PyTree:
    """A PyTree where the leaves are initialized by default initializer."""
    vals, treedef = tree.flatten(template)
    keys = random.split(key, num=len(vals))
    key_tree = tree.unflatten(treedef, keys)
    return tree.map(
        lambda k, s: default_initializer(k, shape=s.shape, dtype=dtype),
        key_tree,
        template,
    )


def sample_dirichlet_pytree(key, alpha: PyTree, S_posterior_samples: int) -> PyTree:
    """Draw independent Dirichlet samples for each leaf.

    Args:
        key: JAX PRNG key.
        alpha: Concentration parameters. Each leaf is a batch of Dirichlets,
            with the simplex on the last axis.
        S_posterior_samples: Number of draws, inserted as a new leading axis.

    Returns:
        A pytree matching `alpha`, with one extra leading axis of size
        `S_posterior_samples`.
    """
    leaves, treedef = tree.flatten(alpha)
    key_tree = tree.unflatten(treedef, random.split(key, len(leaves)))
    return tree.map(
        lambda k, b: random.dirichlet(k, b, shape=(S_posterior_samples, len(b))),
        key_tree,
        alpha,
    )


def subset_patients(key, pytree: PyTree, m_samples: int) -> PyTree:
    """Keep a random subset of patients along the leading axis.

    Args:
        key: JAX PRNG key.
        pytree: Dataset with a shared leading (patient) axis on every leaf.
        m_samples: Number of patients to keep.

    Returns:
        A pytree with `m_samples` rows per leaf.
    """
    n_patients = tree_len(pytree)
    assert m_samples <= n_patients, (m_samples, n_patients)
    indices = random.permutation(key, n_patients)[:m_samples]
    return tree.map(lambda x: x[indices], pytree)


def pytree_holdout_split(
    key, pytree: PyTree, test_size: float = 0.5
) -> tuple[PyTree, PyTree]:
    """Like holdout_split, but apply to a tree-structured dataset."""
    flat_tree = flatten_dict(pytree)
    keys = random.randint(key, shape=(len(flat_tree),), minval=0, maxval=2**31 - 1)
    train = {}
    test = {}

    for i, (path, leaf) in enumerate(flat_tree.items()):
        key = int(keys[i])
        leaf_train, leaf_test = split_multinomial_dataset(
            leaf, test_size, random_state=key
        )
        train[path] = leaf_train
        test[path] = leaf_test

    return unflatten_dict(train), unflatten_dict(test)
