import re
from typing import Sequence

from flax.traverse_util import flatten_dict
from jax import tree
import numpy as np
import jax.numpy as jnp
import pandas as pd
from statkit.dataset import split_multinomial_dataset


class ArraySlot:
    """A placeholder for a shaped (and optionally, dtyped) array."""

    shape: tuple[int]
    dtype: jnp.dtype

    def __init__(self, shape: Sequence[int], dtype=None):
        self.shape = tuple(shape)
        self.dtype = jnp.dtype(dtype)

    def __repr__(self):
        return f"ArraySlot(shape={self.shape}, dtype={self.dtype})"


def _build_nested_dict_from_keys(
    keys: tuple[tuple], values: tuple, input_tree: dict | None = None
) -> dict:
    """Interpret keys as trail in a nested dictionary and assign value at the leaf.

    Example:
    keys: ('a', 'b', 'c'), ('a', 'b', 'd'); value: (3, 4)
     ==> {'a': {'b': {'c': 3, 'd': 4}}}.
    """
    if input_tree is None:
        input_tree = {}

    def _recursively_assign(tree, keys, value):
        if len(keys) == 1:
            tree[keys[0]] = value
            return tree
        tree[keys[0]] = _recursively_assign(tree.get(keys[0], {}), keys[1:], value)
        return tree

    tree = input_tree
    for key, value in zip(keys, values):
        tree = _recursively_assign(tree, key, value)
    return tree


def dataframe_to_pytree(df: pd.DataFrame, to_numpy=True) -> dict:
    """Convert a multi-level column DataFrame to a dictionary of NumPy arrays."""
    # Select the keys up to and including the second last level. Thus, the keys
    # correspond to dataframes of the last level. (Had we selected all levels, then we
    # would have gotten series at the leaves instead of dataframes).
    used_keys = set()
    unique_keys = tuple(
        c[:-1]
        for c in df.columns
        if c[:-1] not in used_keys and (used_keys.add(c[:-1]) or True)
    )
    # And select the corresponding dataframes.
    values = tuple(df[k] for k in unique_keys)
    # keys, values = tuple(zip(*df.items()))
    pytree = _build_nested_dict_from_keys(unique_keys, values)
    metadata = tree.map(lambda x: x.columns, pytree)
    if to_numpy:
        pytree = tree.map(lambda x: x.to_numpy(), pytree)
    return pytree, metadata


def pytree_to_dataframe(pytree, metadata) -> pd.DataFrame:
    """Convert a multi-level column DataFrame to a dictionary of NumPy arrays."""
    flat_tree = flatten_dict(pytree)
    flat_schema = flatten_dict(metadata)
    dataframe_tree = tree.map(
        lambda w, c: pd.DataFrame(w, columns=c), flat_tree, flat_schema
    )
    dataframe = pd.concat(dataframe_tree, axis="columns")
    return dataframe


def one_hot_encode(data: pd.DataFrame) -> pd.DataFrame:
    """Turn dataframe of categories into a multinomial representation."""
    if not all(data.dtypes == "category"):
        raise ValueError("All columns must be of type category.")
    result = {}
    for col in data.columns:
        result[col] = pd.get_dummies(data[col], dtype=int)
    return pd.concat(result, axis=1)


def train_test_split(
    dataframe: pd.DataFrame, test_size: float, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a dataframe with multiple multinomials into train/test sets.

    Args:
        dataframe: two-level column dataframe, where the first column level refers to
            multinomials, and the second level refers to categories within each
            multinomial.
        test_size: Proportion of data to include in the test set.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of train and test dataframes.
    """
    if dataframe.columns.nlevels != 2:
        raise ValueError("Dataframe must have two levels of columns.")
    rng = np.random.default_rng(random_state)

    multinomial_names = dataframe.columns.levels[0]
    tests = {}
    trains = {}
    for name in multinomial_names:
        train_i, test_i = split_multinomial_dataset(
            dataframe[name], test_size=test_size, random_state=rng
        )
        trains[name] = train_i
        tests[name] = test_i
    df_train = pd.concat(trains, axis="columns", names=dataframe.columns.names)
    df_test = pd.concat(tests, axis="columns", names=dataframe.columns.names)
    return df_train, df_test


def split_column_level(
    dataframe: pd.DataFrame,
    level_names: tuple | None = None,
    level: int | None = None,
    separator: str = "/",
) -> pd.DataFrame:
    """Make multi-index column by splitting the column names by a separator.

    Args:
        dataframe: Input to process.
        level: When a multi-index column, split the column at this level. Or all, when
            None.
        level_names: The names of the splitted levels.

    returns: A multi-index column dataframe with the column names split.
    """

    def _split_column(target) -> tuple:
        if isinstance(target, tuple):
            if level is not None:
                center = target[level].split(separator)
                left = target[:level]
                right = target[level + 1 :]
                return (*left, *center, *right)
            else:
                result = ()
                for c in target:
                    result += c.split(separator)
                return result
        return target.split(separator)

    multi_level_col_names = map(_split_column, dataframe.columns)
    names = None
    if level_names is not None:
        left_names = right_names = []
        if level is not None:
            left_names = dataframe.columns.names[:level]
            right_names = dataframe.columns.names[level + 1 :]
        names = [*left_names, *level_names, *right_names]

    col_levels = pd.MultiIndex.from_tuples(multi_level_col_names, names=names)
    return pd.DataFrame(dataframe.to_numpy(), index=dataframe.index, columns=col_levels)


def join_column_level(
    dataframe: pd.DataFrame, level: int, separator: str = "/"
) -> pd.DataFrame:
    """Join the column names at level and level + 1.

    Inverse of `split_column_level`.
    """

    def _join_levels(x):
        middle = separator.join(map(str, x[level : level + 2]))
        return (*x[: level + 1], middle, *x[level + 2 :])

    new_columns = dataframe.columns.map(_join_levels)
    dataframe.columns = new_columns
    return dataframe.droplevel(level, axis="columns")


def _remove_parentheses_text(s):
    """Removes substrings in (along with the) parentheses from the input string."""
    return re.sub(r"\s*\(.*?\)", "", s)


def simplify_wei2024_chronic_condition_names(index: pd.MultiIndex):
    """For readability, simplify the index representation."""
    flat_index = index.map("/".join)
    return flat_index.map(_remove_parentheses_text)


def next_batch(step, permutation, batch_size, *args):
    i_from = step * batch_size
    i_to = (step + 1) * batch_size
    selection = permutation[i_from:i_to]
    if len(args) == 1:
        return tree.map(lambda x: x[selection], args[0])
    return tuple(tree.map(lambda x: x[selection], arg) for arg in args)


def read_multinomial_parquet(path) -> pd.DataFrame:
    """Read a multinomial Parquet dataset and restore its two-level `(channel, category)` columns.

    Parquet files produced by step 01 flatten the column `MultiIndex` into
    `"group/condition/category"` strings. This helper splits the strings and joins the
    outer two levels back into `("group/condition", "category")`.

    Args:
        path: Path to the `.parquet` file.

    Returns:
        DataFrame with two-level `(channel, category)` columns and patient index.
    """
    dataframe = pd.read_parquet(path)
    if not isinstance(dataframe.columns, pd.MultiIndex):
        dataframe = split_column_level(dataframe, level=1)
        dataframe = join_column_level(dataframe, level=0)
    assert isinstance(dataframe.columns, pd.MultiIndex) and dataframe.columns.nlevels == 2
    return dataframe

