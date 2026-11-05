"""Draw the 4x4 prior-dial marginal sparkbar matrix figure.

Reads `marginal.tsv` files produced across the 4x4 grid of cohort sizes
`m ∈ {16, 128, 2048, 32146}` and prior pseudo-counts `η_0 ∈ {0.125, 2, 256, 32768}`,
and renders a compact 4x4 small-multiple sparkbar matrix
(`dial_marginal_grid.{pdf,svg,eps,png}`) sized for inclusion in the PMLR
manuscript.

Example:
    python3 11_dial_figures.py --output=artifacts/11_dial_figures --runs=artifacts/10_dial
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
    r"""Render the 4x4 sparkbar matrix of 6-cluster marginal disease profiles.

    Sized at `figsize=(6.8, 5.8)` so that when included at `\linewidth` (`6.0` in
    in PMLR format), typography renders at `8`–`10` pt to match the manuscript.

    Args:
        df: Combined marginal DataFrame with columns `patients`, `pseudo_counts`,
            `cluster`, `category`, `mean`, `lower`, `upper`, `prevalence`.
        output_path: Destination stem (writes `.png`, `.pdf`, `.svg`, and `.eps`).
    """
    n_rows = len(DIAL_PSEUDO_COUNTS)
    n_cols = len(DIAL_SIZES)
    n_clusters = len(CLUSTERS)
    n_cats = len(CATEGORIES)
    y_pos = np.arange(n_cats)

    fig = plt.figure(figsize=(6.8, 5.8))
    outer = gridspec.GridSpec(
        n_rows,
        n_cols,
        figure=fig,
        wspace=0.09,
        hspace=0.12,
        left=0.22,
        right=0.99,
        top=0.91,
        bottom=0.09,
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
                        fontsize=8.0,
                    )
                    for tick_label, cat in zip(ax.get_yticklabels(), CATEGORIES):
                        tick_label.set_color(GROUP_COLOURS[cat])
                    ax.tick_params(axis="y", length=1.8, pad=2)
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

            if c == 0:
                cell_box = outer[r, c].get_position(fig)
                eta_str = (
                    f"{int(eta_0):,}" if eta_0 >= 1.0 else f"{eta_0:g}"
                )
                fig.text(
                    0.005,
                    0.5 * (cell_box.y0 + cell_box.y1),
                    f"$\\eta_0 = {eta_str}$",
                    ha="left",
                    va="center",
                    fontsize=9.0,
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
        help="Output directory for dial_marginal_grid.{png,pdf,svg,eps}.",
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
