"""Draw the 4x4 prior-dial marginal sparkbar matrix figure.

Reads `marginal.tsv` files from the 4x4 grid of cohort sizes
`m ∈ {16, 128, 2048, 32146}` and prior pseudo-counts
`η_0 ∈ {0.125, 2, 256, 32768}`. Each cell is 64 seeds. The figure averages the
10 runs with the highest training-set ELBO, so one unlucky optimization does
not set the panel. Also writes `dial_selected_runs.tsv`.

Example:
    python3 11_dial_figures.py --output=artifacts/11_dial_figures --runs=artifacts/10_dial --n-best=10 --n-runs=64
"""

import argparse
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DIAL_SIZES = (16, 128, 2048, 32146)
# Plotted top-to-bottom from strongest prior (32,768) to weakest prior (0.125)
# so the vertical axis increases upward like a standard Cartesian plot.
DIAL_PSEUDO_COUNTS = (32768.0, 256.0, 2.0, 0.125)

CLUSTERS = (
    ("Minimal chronic diseases", "Min."),
    ("Cardiovascular and metabolic diseases", "CKM"),
    ("Mental health problems", "MH/GI"),
    ("Degenerative diseases", "Degen."),
    ("Pulmonary diseases", "Pulm."),
    ("Cancer diseases", "Cancer"),
)

# 14 chronic disease categories (Wei et al., 2024) and their tab20 palette hues.
GROUP_COLOURS = {
    "cardiovascular": "#1f77b4",
    "endocrine": "#ff7f0e",
    "gastrointestinal": "#2ca02c",
    "hematologic": "#d62728",
    "immunologic": "#9467bd",
    "integumentary": "#7f7f7f",
    "musculoskeletal": "#e377c2",
    "nervous": "#5c5c5c",
    "oncologic": "#bcbd22",
    "ophthalmologic": "#17becf",
    "psychiatric": "#393b79",
    "pulmonary": "#e6550d",
    "renal": "#31a354",
    "reproductive": "#ad494a",
}
CATEGORIES = tuple(sorted(GROUP_COLOURS.keys()))

N_BEST = 10
N_RUNS = 64
SCORE_COLUMN = "elbo"
_RUN_COLUMNS = ("patients", "pseudo_counts", "seed")
_PROFILE_COLUMNS = ("cluster", "category")
_SUMMARY_COLUMNS = ("mean", "lower", "upper", "prevalence")
_REQUIRED_COLUMNS = _PROFILE_COLUMNS + _SUMMARY_COLUMNS + _RUN_COLUMNS + (SCORE_COLUMN,)


def collect_dial_runs(run_dirs: list[Path]) -> pd.DataFrame:
    """Load and concatenate `marginal.tsv` files from `run_dirs`.

    Args:
        run_dirs: Directories containing `**/marginal.tsv` or a combined TSV file.

    Returns:
        Combined DataFrame covering every `(patients, pseudo_counts)` cell.
    """
    frames = []
    for path in run_dirs:
        if path.is_file():
            frames.append(pd.read_csv(path, sep="\t"))
        else:
            assert path.is_dir(), path
            files = sorted(path.glob("**/marginal.tsv"))
            assert files, f"No marginal.tsv files found under {path}"
            frames.extend(pd.read_csv(f, sep="\t") for f in files)
    df = pd.concat(frames, ignore_index=True)
    return df


def require_dial_grid(df: pd.DataFrame) -> None:
    """Verify that all 16 `(m, η_0)` cells are present in `df`.

    Args:
        df: Combined marginal DataFrame.
    """
    present = set(
        zip(df["patients"].astype(int), df["pseudo_counts"].astype(float))
    )
    missing = [
        (m, eta)
        for eta in DIAL_PSEUDO_COUNTS
        for m in DIAL_SIZES
        if (m, float(eta)) not in present
    ]
    assert not missing, f"Missing (patients, pseudo_counts) cells: {missing}"


def canonicalize_dial_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Copy `df` with `patients` and `pseudo_counts` snapped to the dial grid.

    Args:
        df: Marginal table. `pseudo_counts` may differ from the grid by roundoff.

    Returns:
        Copy whose `patients` values are integers and whose `pseudo_counts`
        values are exactly the entries of `DIAL_PSEUDO_COUNTS`.
    """
    df = df.copy()
    df["patients"] = df["patients"].astype(int)
    raw = df["pseudo_counts"].to_numpy(dtype=float)
    canonical = np.full(raw.shape, np.nan)
    matched = np.zeros(raw.shape, dtype=int)
    for eta in DIAL_PSEUDO_COUNTS:
        hit = np.isclose(raw, float(eta))
        matched += hit.astype(int)
        canonical[hit] = float(eta)
    assert np.all(matched == 1), (
        f"pseudo_counts outside the dial grid: {raw[matched != 1][:5]}"
    )
    df["pseudo_counts"] = canonical
    return df


def pool_best_runs(
    df: pd.DataFrame,
    n_best: int = N_BEST,
    n_runs: int = N_RUNS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average the marginals of the best seeds in each dial cell.

    A cell is one `(patients, pseudo_counts)` pair. Runs in a cell are ranked by
    the training-set `elbo` (higher is better), with `seed` breaking ties. A
    larger ELBO leaves a smaller gap `log p(x) - elbo = KL(q || p(z | x))`.
    The returned profile averages `mean`, `lower`, `upper`, and `prevalence`
    over the `n_best` selected runs. `lower` and `upper` remain each run's
    central 95% posterior interval; their average summarizes those intervals.

    Args:
        df: Concatenated `marginal.tsv` rows, one block per seed.
        n_best: Number of runs to keep in each cell.
        n_runs: Number of seeds required in each cell.

    Returns:
        Pooled marginal table with one row per
        `(patients, pseudo_counts, cluster, category)`, and a selection table
        with one row per seed. `rank` 1 is the best run. `selected` marks the
        runs that were averaged.
    """
    assert n_runs >= 1, n_runs
    assert 1 <= n_best <= n_runs, (n_best, n_runs)
    missing = [column for column in _REQUIRED_COLUMNS if column not in df.columns]
    assert not missing, f"Missing columns: {missing}"
    assert len(df) > 0, "No marginal rows"

    df = canonicalize_dial_keys(df)
    seeds = df["seed"].to_numpy(dtype=float)
    assert np.isfinite(seeds).all(), "Non-finite seed"
    assert np.all(seeds == np.trunc(seeds)), "seed is not an integer"
    df["seed"] = seeds.astype(int)

    for column in _SUMMARY_COLUMNS + (SCORE_COLUMN,):
        values = df[column].to_numpy(dtype=float)
        assert np.isfinite(values).all(), f"Non-finite {column}"

    identity = list(_RUN_COLUMNS + _PROFILE_COLUMNS)
    assert not df.duplicated(identity).any(), (
        "Duplicate cluster/category rows within a run"
    )
    score_max = df.groupby(list(_RUN_COLUMNS), sort=False)[SCORE_COLUMN].transform(
        "max"
    )
    score_min = df.groupby(list(_RUN_COLUMNS), sort=False)[SCORE_COLUMN].transform(
        "min"
    )
    assert np.all(score_max.to_numpy() == score_min.to_numpy()), (
        f"{SCORE_COLUMN} varies within a run"
    )
    prevalence_counts = df.groupby(list(_RUN_COLUMNS + ("cluster",)), sort=False)[
        "prevalence"
    ].nunique()
    assert (prevalence_counts == 1).all(), "prevalence varies within a cluster"

    runs_per_cell = df.groupby(["patients", "pseudo_counts"], sort=False)[
        "seed"
    ].nunique()
    short = runs_per_cell[runs_per_cell != n_runs]
    assert short.empty, f"Cells without {n_runs} seeds: {short.to_dict()}"
    covered = df.groupby(
        ["patients", "pseudo_counts", "cluster", "category"], sort=False
    )["seed"].nunique()
    incomplete = covered[covered != n_runs]
    assert incomplete.empty, (
        "Cluster/category grid is not shared by every seed: "
        f"{incomplete.to_dict()}"
    )

    run_scores = df.groupby(list(_RUN_COLUMNS), as_index=False, sort=False)[
        SCORE_COLUMN
    ].first()
    run_scores = run_scores.sort_values(
        ["patients", "pseudo_counts", SCORE_COLUMN, "seed"],
        ascending=[True, True, False, True],
        kind="mergesort",
    )
    run_scores["rank"] = (
        run_scores.groupby(["patients", "pseudo_counts"], sort=False).cumcount() + 1
    )
    run_scores["selected"] = run_scores["rank"] <= n_best

    chosen = run_scores.loc[run_scores["selected"], list(_RUN_COLUMNS)]
    pooled = df.merge(chosen, on=list(_RUN_COLUMNS), how="inner")
    pooled = pooled.groupby(
        ["patients", "pseudo_counts", "cluster", "category"],
        as_index=False,
        sort=False,
    )[list(_SUMMARY_COLUMNS)].mean()
    assert np.isfinite(pooled[list(_SUMMARY_COLUMNS)].to_numpy(dtype=float)).all()
    profiles_per_run = df.groupby(list(_RUN_COLUMNS), sort=False).size()
    expected_rows = int(
        profiles_per_run.groupby(["patients", "pseudo_counts"]).first().sum()
    )
    assert len(pooled) == expected_rows, (len(pooled), expected_rows)

    selection = run_scores[
        ["patients", "pseudo_counts", "seed", SCORE_COLUMN, "rank", "selected"]
    ].reset_index(drop=True)
    return pooled, selection


def plot_sparkbar_matrix(df: pd.DataFrame, output_path: Path) -> None:
    r"""Render the 4x4 sparkbar matrix of 6-cluster marginal disease profiles.

    Sized at `figsize=(6.8, 5.8)` so that when included at `\linewidth` (`6.0` in
    in PMLR format), typography renders at `8`–`10` pt to match the manuscript.

    Args:
        df: One row per `(patients, pseudo_counts, cluster, category)`. `mean`,
            `lower`, and `upper` are averages over the selected runs.
        output_path: Destination stem (writes `.png`, `.pdf`, `.svg`, and `.eps`).
    """
    n_rows = len(DIAL_PSEUDO_COUNTS)
    n_cols = len(DIAL_SIZES)
    n_clusters = len(CLUSTERS)
    n_cats = len(CATEGORIES)
    y_pos = np.arange(n_cats)

    fig = plt.figure(figsize=(6.8, 7.5))
    outer = gridspec.GridSpec(
        n_rows,
        n_cols,
        figure=fig,
        wspace=0.09,
        hspace=0.09,
        left=0.21,
        right=0.99,
        top=0.92,
        bottom=0.07,
    )

    for r, eta_0 in enumerate(DIAL_PSEUDO_COUNTS):
        for c, m_size in enumerate(DIAL_SIZES):
            cell_df = df[
                (df["patients"].astype(int) == m_size)
                & (np.isclose(df["pseudo_counts"].astype(float), eta_0))
            ]
            inner = gridspec.GridSpecFromSubplotSpec(
                1,
                n_clusters,
                subplot_spec=outer[r, c],
                wspace=0.05,
            )

            is_diagonal = (n_rows - 1 - r) == c

            for k, (cluster_full, cluster_short) in enumerate(CLUSTERS):
                ax = fig.add_subplot(inner[0, k])
                sub = (
                    cell_df[cell_df["cluster"] == cluster_full]
                    .set_index("category")
                    .reindex(CATEGORIES)
                )
                means = sub["mean"].to_numpy()
                lowers = np.clip(means - sub["lower"].to_numpy(), 0.0, 1.0)
                uppers = np.clip(sub["upper"].to_numpy() - means, 0.0, 1.0)
                colours = [GROUP_COLOURS[cat] for cat in CATEGORIES]

                if is_diagonal:
                    ax.set_facecolor("#f7f9fc")

                ax.axvline(0.5, color="0.88", linewidth=0.45, linestyle="--", zorder=0)
                ax.barh(
                    y_pos,
                    means,
                    height=0.78,
                    color=colours,
                    edgecolor="none",
                    zorder=2,
                )
                ax.errorbar(
                    means,
                    y_pos,
                    xerr=np.vstack([lowers, uppers]),
                    fmt="none",
                    ecolor="0.25",
                    elinewidth=0.45,
                    capsize=0.0,
                    zorder=3,
                )

                ax.set_xlim(0.0, 1.0)
                ax.set_ylim(-0.6, n_cats - 0.4)
                ax.invert_yaxis()

                for spine in ax.spines.values():
                    spine.set_linewidth(0.4)
                    spine.set_color("0.80")
                if k == 0:
                    ax.spines["left"].set_color("0.25")
                    ax.spines["left"].set_linewidth(0.75)
                if k == n_clusters - 1:
                    ax.spines["right"].set_color("0.25")
                    ax.spines["right"].set_linewidth(0.75)
                ax.spines["top"].set_color("0.25")
                ax.spines["top"].set_linewidth(0.75)
                ax.spines["bottom"].set_color("0.25")
                ax.spines["bottom"].set_linewidth(0.75)

                if c == 0 and k == 0:
                    ax.set_yticks(y_pos)
                    ax.set_yticklabels(
                        [cat.capitalize() for cat in CATEGORIES],
                        fontsize=6.8,
                    )
                    for tick_label, cat in zip(ax.get_yticklabels(), CATEGORIES):
                        tick_label.set_color(GROUP_COLOURS[cat])
                    ax.tick_params(axis="y", length=1.8, pad=2)
                    eta_str = (
                        f"{int(eta_0):,}" if eta_0 >= 1.0 else f"{eta_0:g}"
                    )
                    ax.set_ylabel(
                        f"$\\eta_0 = {eta_str}$",
                        fontsize=9.0,
                        fontweight="bold",
                        labelpad=6,
                    )
                else:
                    ax.set_yticks([])

                if r == n_rows - 1:
                    if k == 0:
                        ax.set_xticks([0.0, 0.5])
                        ax.set_xticklabels(["0", ".5"], fontsize=7.0, color="0.30")
                    elif k == n_clusters - 1:
                        ax.set_xticks([0.5, 1.0])
                        ax.set_xticklabels([".5", "1"], fontsize=7.0, color="0.30")
                    else:
                        ax.set_xticks([0.5])
                        ax.set_xticklabels([".5"], fontsize=7.0, color="0.30")
                    ax.tick_params(axis="x", length=1.5, pad=1.5)
                else:
                    ax.set_xticks([])

                if r == 0:
                    ax.set_title(
                        cluster_short,
                        fontsize=7.5,
                        pad=2.5,
                        color="0.15",
                        rotation=35,
                        ha="left",
                        rotation_mode="anchor",
                    )

            if r == 0:
                cell_box = outer[r, c].get_position(fig)
                fig.text(
                    0.5 * (cell_box.x0 + cell_box.x1),
                    cell_box.y1 + 0.055,
                    f"$m = {m_size:,}$",
                    ha="center",
                    va="bottom",
                    fontsize=9.5,
                    fontweight="bold",
                )

    fig.text(
        0.605,
        0.02,
        "Category presence probability $w_{Gk}$ per cluster",
        ha="center",
        va="center",
        fontsize=10.0,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".eps"), bbox_inches="tight")
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        action="append",
        required=True,
        type=Path,
        help="Directory of marginal.tsv files or path to a combined TSV file.",
    )
    parser.add_argument(
        "--output",
        default=Path(__file__).parent.parent.parent / "artifacts" / "11_dial_figures",
        type=Path,
        help="Output directory for dial_marginal_grid and dial_selected_runs.tsv.",
    )
    parser.add_argument(
        "--n-best",
        default=N_BEST,
        type=int,
        help="Highest training-set ELBO runs to average in each cell.",
    )
    parser.add_argument(
        "--n-runs",
        default=N_RUNS,
        type=int,
        help="Seeds required in each (patients, pseudo_counts) cell.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Pool the best dial runs and draw the 4x4 sparkbar matrix."""
    args = parse_args(argv)
    df = collect_dial_runs(args.runs)
    pooled, selected = pool_best_runs(df, n_best=args.n_best, n_runs=args.n_runs)
    require_dial_grid(pooled)
    args.output.mkdir(parents=True, exist_ok=True)
    selected.to_csv(args.output / "dial_selected_runs.tsv", sep="\t", index=False)
    plot_sparkbar_matrix(pooled, args.output / "dial_marginal_grid")


if __name__ == "__main__":
    main()
