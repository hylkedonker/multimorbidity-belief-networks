"""Draw the ablation perplexity figures from finished run logs.

This is a separate pipeline task from training. It reads `run.log` files
written by the ablation array and writes two figures, training perplexity and
hold-out perplexity, on a logarithmic patient axis.

The figure shows four series: the single-cluster baseline, latent class
analysis, the full belief net with a uniform emission prior (`08_uniform.py`),
and the full belief net with the literature emission prior (`07_cap.py`).
The unamortized uniform model (`04_flat.py`) and the literature-prior
ablations without the amortizer or without `CapLayer` (`05_prior.py`,
`06_amort.py`) are written to the table only.

Example:
    python3 09_figures.py --output=artifacts/09_figures --runs=runs/one --runs=runs/two
"""

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt


COHORT_SIZES = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32146]
# Plotted series, in legend order. Literature-prior ablations that sit on the
# same curve, and the uniform model without `CapLayer`, stay in the table.
PLOTTED = (
    ("02_baseline", "Baseline, $K = 1$", "tab:blue", "-", "o"),
    ("03_lca", "Latent class analysis", "tab:orange", "-", "s"),
    ("08_uniform", "Belief net, uniform prior", "tab:green", "-", "^"),
    ("07_cap", "Belief net, literature prior", "tab:red", "-", "D"),
)
TABLED = ("04_flat", "05_prior", "06_amort")
_PERPLEXITY = re.compile(
    r"train/perplexity=([0-9.]+); holdout/perplexity=([0-9.]+)"
)


def read_perplexity(path: Path) -> tuple[float, float]:
    """Read the final train and hold-out perplexity from one run log.

    Args:
        path: Log file containing one `train/perplexity` record.

    Returns:
        Train perplexity and hold-out perplexity.
    """
    matches = _PERPLEXITY.findall(path.read_text())
    assert len(matches) == 1, (path, len(matches))
    train, holdout = matches[0]
    return float(train), float(holdout)


def collect_runs(
    run_dirs: list[Path],
) -> dict[tuple[str, int], tuple[float, float]]:
    """Collect perplexity by script stem and cohort size.

    Args:
        run_dirs: Directories whose children are `<script>/n<size>/run.log`.

    Returns:
        Map from `(stem, cohort size)` to `(train perplexity, hold-out perplexity)`.
    """
    found: dict[tuple[str, int], tuple[float, float]] = {}
    for run_dir in run_dirs:
        assert run_dir.is_dir(), run_dir
        logs = sorted(run_dir.glob("*/*/run.log"))
        assert logs, f"No run logs under {run_dir}"
        for path in logs:
            stem = path.parents[1].name
            size_name = path.parent.name
            assert size_name.startswith("n") and size_name[1:].isdigit(), path
            key = (stem, int(size_name[1:]))
            assert key not in found, (key, path)
            found[key] = read_perplexity(path)
    return found


def require_sweep(
    rows: dict[tuple[str, int], tuple[float, float]], stems: tuple[str, ...]
) -> None:
    """Fail if any plotted or tabulated stem is missing a cohort size.

    Args:
        rows: Perplexity records keyed by `(stem, cohort size)`.
        stems: Script stems that the figure task must retain.
    """
    missing = [
        (stem, size)
        for stem in stems
        for size in COHORT_SIZES
        if (stem, size) not in rows
    ]
    assert not missing, missing


def write_table(
    path: Path, rows: dict[tuple[str, int], tuple[float, float]], stems: tuple[str, ...]
) -> None:
    """Write train and hold-out perplexity for `stems` at every cohort size.

    Args:
        path: Destination TSV path.
        rows: Perplexity records keyed by `(stem, cohort size)`.
        stems: Script stems, in row order.
    """
    lines = ["script\tpatients\ttrain_perplexity\tholdout_perplexity"]
    for stem in stems:
        for size in COHORT_SIZES:
            train, holdout = rows[(stem, size)]
            lines.append(f"{stem}\t{size}\t{train:.4f}\t{holdout:.4f}")
    path.write_text("\n".join(lines) + "\n")


def plot_perplexity(
    path: Path,
    rows: dict[tuple[str, int], tuple[float, float]],
    column: int,
    ylabel: str,
) -> None:
    """Plot one perplexity panel against cohort size.

    The panel is `4` by `3` inches, with both axes gridded and the perplexity
    axis starting at `1`, the value of a perfect prediction. The panel name is
    the y-axis label.

    Args:
        path: Figure path. Writes `.png`, `.pdf`, `.svg`, and `.eps`.
        rows: Perplexity records keyed by `(stem, cohort size)`.
        column: `0` for train perplexity and `1` for hold-out perplexity.
        ylabel: Y-axis label, naming the perplexity split.
    """
    fig, ax = plt.subplots(figsize=(4, 3))
    for stem, label, color, linestyle, marker in PLOTTED:
        perplexity = [rows[(stem, size)][column] for size in COHORT_SIZES]
        assert min(perplexity) >= 1.0, (stem, min(perplexity))
        ax.plot(
            COHORT_SIZES,
            perplexity,
            color=color,
            linestyle=linestyle,
            marker=marker,
            markersize=4,
            linewidth=1.2,
            label=label,
        )
    ax.set_xscale("log")
    ax.set_xticks(COHORT_SIZES)
    ax.set_xticklabels(
        [f"{size:,}" for size in COHORT_SIZES],
        rotation=45,
        ha="right",
        fontsize=8,
    )
    ax.tick_params(axis="y", labelsize=8)
    ax.set_xlabel("Patients", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    # Perplexity is bounded below by 1, a perfect predictive distribution.
    ax.set_ylim(bottom=1.0)
    ax.set_axisbelow(True)
    ax.grid(True, color="0.85", linewidth=0.6)
    legend = ax.legend(
        frameon=True, fontsize=8, fancybox=False, edgecolor="0.8", framealpha=1.0
    )
    legend.get_frame().set_linewidth(0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=200)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".svg"))
    fig.savefig(path.with_suffix(".eps"))
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse figure-task arguments.

    Args:
        argv: Argument list, excluding the program name. Defaults to `sys.argv`.

    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        action="append",
        required=True,
        type=Path,
        help="Directory of <script>/n<size>/run.log trees. Repeat to merge runs.",
    )
    parser.add_argument(
        "--output",
        default=Path(__file__).parent.parent.parent / "artifacts" / "09_figures",
        type=Path,
        help="Artifact directory for 09_figures.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Write the two perplexity figures and the full perplexity table."""
    args = parse_args(argv)
    rows = collect_runs(args.runs)
    stems = tuple(stem for stem, *_rest in PLOTTED) + TABLED
    require_sweep(rows, stems)
    args.output.mkdir(parents=True, exist_ok=True)
    write_table(args.output / "perplexity.tsv", rows, stems)
    plot_perplexity(
        args.output / "ablation_train_perplexity.png",
        rows,
        column=0,
        ylabel="Training perplexity",
    )
    plot_perplexity(
        args.output / "ablation_holdout_perplexity.png",
        rows,
        column=1,
        ylabel="Hold-out perplexity",
    )


if __name__ == "__main__":
    main()
