"""Tests for selecting and pooling prior-dial runs."""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_SPEC = importlib.util.spec_from_file_location(
    "dial_figures", Path(__file__).with_name("11_dial_figures.py")
)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)
pool_best_runs = _MODULE.pool_best_runs


def _marginals(
    runs: list[tuple[int, float, float]],
    *,
    patients: int = 16,
    eta: float = 0.125,
) -> pd.DataFrame:
    """Build one dial cell.

    Args:
        runs: `(seed, elbo, mean)` for each restart.
        patients: Cohort size `m`.
        eta: Prior pseudo-count `η_0`.
    """
    rows = []
    for seed, score, mean in runs:
        for cluster, prevalence in (
            ("Minimal chronic diseases", 0.25),
            ("Cancer diseases", 0.75),
        ):
            for category in ("cardiovascular", "endocrine"):
                rows.append(
                    {
                        "cluster": cluster,
                        "category": category,
                        "mean": mean,
                        "lower": mean - 0.1,
                        "upper": mean + 0.1,
                        "prevalence": prevalence + seed / 100,
                        "patients": patients,
                        "pseudo_counts": eta,
                        "seed": seed,
                        "elbo": score,
                    }
                )
    return pd.DataFrame(rows)


def _assert_fails(fn) -> None:
    """Assert that `fn` fails an invariant."""
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError("expected AssertionError")


def test_averages_only_the_highest_training_elbo_runs() -> None:
    """Each cell averages the posterior summaries of its highest-ELBO seeds."""
    small = _marginals(
        [
            (0, -1.3, 0.30),
            (1, -1.1, 0.10),
            (2, -1.2, 0.20),
            (3, -2.0, 0.90),
        ]
    )
    large = _marginals(
        [
            (0, -1.4, 0.50),
            (1, -1.2, 0.40),
            (2, -1.3, 0.60),
            (3, -1.1, 0.70),
        ],
        patients=128,
        eta=2.0,
    )
    pooled, selected = pool_best_runs(
        pd.concat([small, large], ignore_index=True), n_best=2, n_runs=4
    )

    small_selected = selected[(selected["patients"] == 16) & selected["selected"]]
    assert small_selected["seed"].tolist() == [1, 2]
    small_pooled = pooled[pooled["patients"] == 16]
    assert np.allclose(small_pooled["mean"], 0.15)
    assert np.allclose(small_pooled["lower"], 0.05)
    assert np.allclose(small_pooled["upper"], 0.25)
    minimal = small_pooled[small_pooled["cluster"] == "Minimal chronic diseases"]
    assert np.allclose(minimal["prevalence"], 0.265)

    large_selected = selected[(selected["patients"] == 128) & selected["selected"]]
    assert large_selected["seed"].tolist() == [3, 1]
    large_pooled = pooled[pooled["patients"] == 128]
    assert np.allclose(large_pooled["mean"], 0.55)


def test_ties_keep_the_smaller_seed() -> None:
    """Equal training-set ELBO keeps the smaller `seed`."""
    frame = _marginals(
        [
            (0, -1.5, 0.2),
            (1, -1.0, 0.4),
            (2, -1.0, 0.8),
            (3, -2.0, 0.1),
        ]
    )
    pooled, selected = pool_best_runs(frame, n_best=1, n_runs=4)
    chosen = selected.loc[selected["selected"], "seed"].tolist()
    assert chosen == [1]
    assert np.allclose(pooled["mean"], 0.4)


def test_snaps_pseudo_counts_onto_the_dial_grid() -> None:
    """Roundoff in `pseudo_counts` still counts as one cell."""
    frame = _marginals(
        [
            (0, 1.3, 0.1),
            (1, 1.2, 0.2),
            (2, 1.1, 0.3),
            (3, 1.0, 0.4),
        ]
    )
    frame.loc[frame["seed"] < 2, "pseudo_counts"] = 0.125 + 1e-10
    pooled, _ = pool_best_runs(frame, n_best=1, n_runs=4)
    assert set(pooled["pseudo_counts"]) == {0.125}
    assert np.allclose(pooled["mean"], 0.1)


def test_requires_every_seed() -> None:
    """A cell with fewer than `n_runs` seeds fails."""
    frame = _marginals([(0, 1.0, 0.2), (1, 1.1, 0.3), (2, 1.2, 0.4)])
    _assert_fails(lambda: pool_best_runs(frame, n_best=1, n_runs=4))


def test_rejects_a_score_that_varies_within_a_run() -> None:
    """One seed must carry a single `elbo`."""
    frame = _marginals([(0, 1.0, 0.2), (1, 1.1, 0.3), (2, 1.2, 0.4), (3, 1.3, 0.5)])
    frame.loc[0, "elbo"] = 9.0
    _assert_fails(lambda: pool_best_runs(frame, n_best=1, n_runs=4))


def test_rejects_pseudo_counts_outside_the_grid() -> None:
    """An off-grid prior pseudo-count fails."""
    frame = _marginals(
        [(0, 1.0, 0.2), (1, 1.1, 0.3), (2, 1.2, 0.4), (3, 1.3, 0.5)],
        eta=3.0,
    )
    _assert_fails(lambda: pool_best_runs(frame, n_best=1, n_runs=4))


if __name__ == "__main__":
    test_averages_only_the_highest_training_elbo_runs()
    test_ties_keep_the_smaller_seed()
    test_snaps_pseudo_counts_onto_the_dial_grid()
    test_requires_every_seed()
    test_rejects_a_score_that_varies_within_a_run()
    test_rejects_pseudo_counts_outside_the_grid()
