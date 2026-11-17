from matplotlib import pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from toplot.weights import _bar


def bar_plot_stacked(
    dataframe,
    group_colour_pair: dict,
    quantile_range=(0.025, 0.975),
    height="mean",
    ax=None,
    labels: bool = True,
    fontsize=None,
    transpose: bool = False,
):
    """Plot posterior of a topic as probability bars by stacking categories per set."""
    if ax is None:
        ax = plt.gca()

    if dataframe.columns.nlevels < 2:
        raise ValueError("Dataframe must have two-level columns.")

    if len(dataframe.columns.unique()) < len(dataframe.columns):
        raise ValueError("Dataframe column names must be uniquely identifiable.")

    height_fn = np.mean
    if height == "mean":
        height_fn = np.mean
    elif height == "median":
        height_fn = np.median

    # Compute summary statistics of the posterior samples.
    estimate = dataframe.apply(height_fn, axis="rows")
    lower = dataframe.quantile(q=quantile_range[0], axis=0)
    upper = dataframe.quantile(q=quantile_range[1], axis=0)
    # The error bars are the distance from the mean to the quantiles.
    err = pd.concat([estimate - lower, upper - estimate], axis="columns")

    # if np.any(err < -1e-6):
    #     msg = "Negative error bars detected."
    #     if height == "mean":
    #         msg += " Consider settings the height to the median."
    #     raise ValueError(msg)

    # Make a bar per leaf by stacking the categories on top of each other --> the per
    # category bar offsets (relative to y = 0) are the cumulative distribution.
    p_cum = estimate.groupby(level=0).cumsum()

    # For each leaf.
    for feature_name in dataframe.columns.unique(level=0):
        feature_weights = estimate.loc[feature_name]
        feature_err = err.loc[feature_name]
        feature_cum = p_cum.loc[feature_name]
        offsets = np.pad(
            feature_cum, pad_width=(1, 0), mode="constant", constant_values=0
        )

        feature_categories = dataframe[feature_name].columns
        n_categories = len(feature_weights)
        for j, category in enumerate(feature_categories):
            # color = cmap(0.1)
            color = "white"
            if category == "1":
                color = group_colour_pair[feature_name.split("/")[0]]
            # Plot error bars for all but the last category.
            err_j = feature_err.loc[category].to_numpy().reshape(2, 1)
            err_j = np.clip(err_j, a_min=1e-6, a_max=1.0)
            if j == n_categories - 1:
                err_j = None

            _bar(
                feature_name,
                sizes=feature_weights.loc[category],
                offsets=offsets[j],
                error_bars=err_j,
                color=color,
                transpose=transpose,
                ax=ax,
            )
            if labels:
                text_properties = dict(
                    s=category, ha="center", va="center", fontsize=fontsize
                )
                position = offsets[j] + feature_weights.loc[category] / 2
                if not transpose:
                    ax.text(x=feature_name, y=position, **text_properties)
                else:
                    ax.text(x=position, y=feature_name, **text_properties)
    # Rotate the x-axis labels.
    if not transpose:
        ax.tick_params(axis="x", labelrotation=90, labelsize=fontsize)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.25))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.05))
        ax.set_ylabel("Probability")
    else:
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        ax.xaxis.set_major_locator(plt.MultipleLocator(0.25))
        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.05))
        ax.set_xlabel("Probability")
    ax.grid()
    return ax
