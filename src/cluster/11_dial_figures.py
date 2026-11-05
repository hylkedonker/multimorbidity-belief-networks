"""Draw the 4x4 prior-dial marginal sparkbar matrix figure.

Reads `marginal.tsv` files produced across the 4x4 grid of cohort sizes
`m ∈ {16, 128, 2048, 32146}` and prior pseudo-counts `η_0 ∈ {0.125, 2, 256, 32768}`,
and renders a compact 4x4 small-multiple sparkbar matrix (`dial_marginal_grid.pdf`
and `dial_marginal_grid.png`) suitable for single-page width in PMLR format.

Example:
    python3 11_dial_figures.py --output=artifacts --runs=runs/dial
"""

import argparse
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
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


def plot_sparkbar_matrix(df: pd.DataFrame, output_path: Path) -> None:
    """Render the 4x4 sparkbar matrix of 6-cluster marginal disease profiles.

    Args:
        df: Combined marginal DataFrame with columns `patients`, `pseudo_counts`,
            `cluster`, `category`, `mean`, `lower`, `upper`, `prevalence`.
        output_path: Destination stem (writes `.png` and `.pdf`).
    """
    n_rows = len(DIAL_PSEUDO_COUNTS)
    n_cols = len(DIAL_SIZES)
    n_clusters = len(CLUSTERS)
    n_cats = len(CATEGORIES)
    y_pos = np.arange(n_cats)

    fig = plt.figure(figsize=(11.5, 8.8))
    outer = gridspec.GridSpec(
        n_rows,
        n_cols,
        figure=fig,
        wspace=0.10,
        hspace=0.14,
        left=0.15,
        right=0.985,
        top=0.90,
        bottom=0.08,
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
                wspace=0.06,
            )

            # Highlight the constant-ratio diagonal (η_0 / m ≈ 1 / 8).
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

                ax.axvline(0.5, color="0.88", linewidth=0.5, linestyle="--", zorder=0)
                ax.barh(
                    y_pos,
                    means,
                    height=0.76,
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
                    elinewidth=0.55,
                    capsize=0.0,
                    zorder=3,
                )

                ax.set_xlim(0.0, 1.0)
                ax.set_ylim(-0.6, n_cats - 0.4)
                ax.invert_yaxis()

                # Spine styling: crisp outer border on each 6-lane cell, subtle inner dividers.
                for spine in ax.spines.values():
                    spine.set_linewidth(0.45)
                    spine.set_color("0.80")
                if k == 0:
                    ax.spines["left"].set_color("0.25")
                    ax.spines["left"].set_linewidth(0.85)
                if k == n_clusters - 1:
                    ax.spines["right"].set_color("0.25")
                    ax.spines["right"].set_linewidth(0.85)
                ax.spines["top"].set_color("0.25")
                ax.spines["top"].set_linewidth(0.85)
                ax.spines["bottom"].set_color("0.25")
                ax.spines["bottom"].set_linewidth(0.85)

                # Y-axis labels only on the very first lane of the leftmost column.
                if c == 0 and k == 0:
                    ax.set_yticks(y_pos)
                    ax.set_yticklabels(
                        [cat.capitalize() for cat in CATEGORIES],
                        fontsize=7.5,
                        fontweight="medium",
                    )
                    for tick_label, cat in zip(ax.get_yticklabels(), CATEGORIES):
                        tick_label.set_color(GROUP_COLOURS[cat])
                    ax.tick_params(axis="y", length=2, pad=2)
                else:
                    ax.set_yticks([])

                # X-axis ticks only on the bottom row.
                if r == n_rows - 1:
                    if k == 0:
                        ax.set_xticks([0.0, 0.5])
                        ax.set_xticklabels(["0", ".5"], fontsize=6.0, color="0.35")
                    elif k == n_clusters - 1:
                        ax.set_xticks([0.5, 1.0])
                        ax.set_xticklabels([".5", "1"], fontsize=6.0, color="0.35")
                    else:
                        ax.set_xticks([0.5])
                        ax.set_xticklabels([".5"], fontsize=6.0, color="0.35")
                    ax.tick_params(axis="x", length=1.8, pad=1.5)
                else:
                    ax.set_xticks([])

                # Cluster short header only on the top row.
                if r == 0:
                    ax.set_title(
                        cluster_short,
                        fontsize=7.0,
                        fontweight="bold",
                        pad=3,
                        color="0.15",
                    )

            # Macro column header (m = ...) above the top row.
            if r == 0:
                cell_box = outer[r, c].get_position(fig)
                fig.text(
                    0.5 * (cell_box.x0 + cell_box.x1),
                    cell_box.y1 + 0.032,
                    f"$m = {m_size:,}$ patients",
                    ha="center",
                    va="bottom",
                    fontsize=9.5,
                    fontweight="bold",
                )

            # Macro row label (η_0 = ...) to the left of the first column.
            if c == 0:
                cell_box = outer[r, c].get_position(fig)
                eta_str = (
                    f"{int(eta_0):,}" if eta_0 >= 1.0 else f"{eta_0:g}"
                )
                fig.text(
                    0.012,
                    0.5 * (cell_box.y0 + cell_box.y1),
                    f"Prior\n$\\eta_0 = {eta_str}$",
                    ha="left",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                )

    fig.text(
        0.56,
        0.02,
        "Category presence probability $w_{Gk}$ per cluster",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
    )

    legend_Note = (
        "Clusters (left to right in each cell): "
        "Min. = Minimal chronic diseases, "
        "CKM = Cardio-kidney-metabolic, "
        "MH/GI = Mental health (prior) → Digestive & genitourinary (data), "
        "Degen. = Degenerative, "
        "Pulm. = Pulmonary/Cardiorespiratory, "
        "Cancer = Cancer"
    )
    fig.text(
        0.56,
        0.965,
        legend_Note,
        ha="center",
        va="center",
        fontsize=7.5,
        color="0.25",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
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
        required=True,
        type=Path,
        help="Output directory for dial_marginal_grid.{png,pdf}.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Collect dial runs and draw the 4x4 sparkbar matrix."""
    args = parse_args(argv)
    df = collect_dial_runs(args.runs)
    require_dial_grid(df)
    args.output.mkdir(parents=True, exist_ok=True)
    plot_sparkbar_matrix(df, args.output / "dial_marginal_grid")


if __name__ == "__main__":
    main()
