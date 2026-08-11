"""Lightweight plotting helpers."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(A, title=None):
    """Display a matrix with a colorbar and optional title."""
    plt.figure()
    plt.imshow(A)
    plt.colorbar()
    if title:
        plt.title(title)
    plt.show()


def set_plot_style_defaults(
    font_size: int = 14,
    axes_title_size: int = 18,
    axes_label_size: int = 16,
    tick_label_size: int = 14,
    legend_size: int = 14,
    figure_title_size: int = 20,
) -> None:
    """Apply a consistent plotting style suitable for result figures."""
    plt.rcParams.update(
        {
            "font.size": font_size,
            "axes.titlesize": axes_title_size,
            "axes.labelsize": axes_label_size,
            "xtick.labelsize": tick_label_size,
            "ytick.labelsize": tick_label_size,
            "legend.fontsize": legend_size,
            "figure.titlesize": figure_title_size,
        }
    )


def plot_permutation_histogram_grid(
    method_pairs: Sequence[tuple[str, str]],
    win_distributions: Sequence[np.ndarray],
    observed_wins: Sequence[int],
    p_values: Sequence[float],
    cols: int = 3,
    bins: int = 40,
    save_path: str | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot null win-count distributions for pairwise permutation tests."""
    if not (
        len(method_pairs)
        == len(win_distributions)
        == len(observed_wins)
        == len(p_values)
    ):
        raise ValueError("All plotting input sequences must have the same length.")

    n_plots = len(method_pairs)
    rows = (n_plots + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4.5 * rows))
    axes = np.atleast_1d(axes).ravel()

    for idx, ((method1, method2), win_dist, obs, p_val) in enumerate(
        zip(method_pairs, win_distributions, observed_wins, p_values, strict=True)
    ):
        ax = axes[idx]
        ax.hist(win_dist, bins=bins, alpha=1.0, label="Null Distribution")
        ax.axvline(obs, color="red", linestyle="--", label="Observed Wins")
        ax.set_title(f"{method1} vs {method2}\np = {p_val:.4f}")
        ax.set_xlabel(f"Wins for {method1}")
        ax.set_ylabel("Frequency")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

    for i in range(n_plots, len(axes)):
        fig.delaxes(axes[i])

    fig.tight_layout()
    if save_path:
        save_target = Path(save_path)
        save_target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_target, format=save_target.suffix.lstrip(".") or "pdf")
    if show:
        plt.show()

    return fig


def plot_pairwise_method_scatter_grid(
    df: pd.DataFrame,
    method_columns: Sequence[str],
    cols: int = 3,
    point_alpha: float = 0.6,
    point_size: float = 15.0,
    xlim: tuple[float, float] = (0.0, 1.0),
    ylim: tuple[float, float] = (0.0, 1.0),
    title: str | None = None,
    save_path: str | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot pairwise x-vs-y scatter charts for method score columns."""
    missing = [col for col in method_columns if col not in df.columns]
    if missing:
        raise KeyError(f"Columns not found in DataFrame: {missing}")

    method_pairs = list(combinations(method_columns, 2))
    n_plots = len(method_pairs)
    rows = (n_plots + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 6 * rows))
    axes = np.atleast_1d(axes).ravel()

    for idx, (method1, method2) in enumerate(method_pairs):
        ax = axes[idx]
        ax.scatter(df[method1], df[method2], alpha=point_alpha, s=point_size)
        ax.plot([xlim[0], xlim[1]], [ylim[0], ylim[1]], "r--", linewidth=1.2)
        ax.set_xlabel(method1)
        ax.set_ylabel(method2)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_title(f"{method1} vs {method2}")
        ax.grid(True, linestyle="--", alpha=0.4)

    for i in range(n_plots, len(axes)):
        fig.delaxes(axes[i])

    if title:
        fig.suptitle(title)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
    else:
        fig.tight_layout()

    if save_path:
        save_target = Path(save_path)
        save_target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_target, format=save_target.suffix.lstrip(".") or "pdf")
    if show:
        plt.show()

    return fig
