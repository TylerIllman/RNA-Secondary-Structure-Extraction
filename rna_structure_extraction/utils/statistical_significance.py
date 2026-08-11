"""Statistical significance helpers for extraction result comparisons."""

from __future__ import annotations

from itertools import permutations
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def _as_rng(random_state: int | np.random.Generator | None) -> np.random.Generator:
    if isinstance(random_state, np.random.Generator):
        return random_state
    return np.random.default_rng(random_state)


def infer_method_columns(
    df: pd.DataFrame,
    suffix: str = "f1",
    exclude_contains: Optional[Sequence[str]] = ("ufold",),
) -> list[str]:
    """
    Infer score columns from a results DataFrame.

    Matching is case-insensitive on both suffix and exclusions.
    """
    suffix_norm = suffix.lower()
    exclusions = [x.lower() for x in (exclude_contains or [])]

    selected: list[str] = []
    for col in df.columns:
        col_norm = col.lower()
        if not col_norm.endswith(suffix_norm):
            continue
        if any(excl in col_norm for excl in exclusions):
            continue
        selected.append(col)
    return selected


def bootstrap_permutation_test(
    A: np.ndarray,
    B: np.ndarray,
    n_permutations: int = 10000,
    random_state: int | np.random.Generator | None = None,
) -> Tuple[int, int, float, np.ndarray]:
    """Run a one-tailed permutation test for win-count superiority: `A > B`."""
    A_arr = np.asarray(A)
    B_arr = np.asarray(B)
    if A_arr.shape != B_arr.shape:
        raise ValueError("Inputs must have the same shape.")
    if A_arr.ndim != 1:
        A_arr = A_arr.reshape(-1)
        B_arr = B_arr.reshape(-1)
    if n_permutations <= 0:
        raise ValueError("n_permutations must be a positive integer.")

    rng = _as_rng(random_state)

    observed_wins = int(np.sum(A_arr > B_arr))
    total = int(A_arr.size)

    win_counts = np.empty(n_permutations, dtype=np.int32)
    for i in range(n_permutations):
        flip_mask = rng.random(total) < 0.5
        m1 = np.where(flip_mask, B_arr, A_arr)
        m2 = np.where(flip_mask, A_arr, B_arr)
        win_counts[i] = int(np.sum(m1 > m2))

    # Laplace-smoothed one-tailed p-value.
    p_value = (float(np.sum(win_counts >= observed_wins)) + 1.0) / (
        n_permutations + 1.0
    )
    return observed_wins, total, p_value, win_counts


def run_all_pairwise_tests(
    df: pd.DataFrame,
    method_columns: Sequence[str],
    return_multiplot: bool = True,
    save_path: Optional[str] = None,
    n_permutations: int = 10000,
    random_state: int | np.random.Generator | None = None,
    show_plot: bool = True,
) -> pd.DataFrame:
    """
    Run directional pairwise tests for all method permutations (`A > B` and `B > A`).
    """
    missing = [col for col in method_columns if col not in df.columns]
    if missing:
        raise KeyError(f"Columns not found in DataFrame: {missing}")

    rng = _as_rng(random_state)
    method_pairs = list(permutations(method_columns, 2))
    results: list[dict[str, object]] = []

    hist_pairs: list[tuple[str, str]] = []
    hist_wins: list[int] = []
    hist_pvals: list[float] = []
    hist_dists: list[np.ndarray] = []

    for method1, method2 in method_pairs:
        A = df[method1].to_numpy()
        B = df[method2].to_numpy()
        obs_wins, total, p_value, win_dist = bootstrap_permutation_test(
            A, B, n_permutations=n_permutations, random_state=rng
        )

        results.append(
            {
                "Method 1": method1,
                "Method 2": method2,
                "Observed Wins": obs_wins,
                "Total Comparisons": total,
                "P-Value (A > B)": p_value,
            }
        )

        if return_multiplot:
            hist_pairs.append((method1, method2))
            hist_wins.append(obs_wins)
            hist_pvals.append(p_value)
            hist_dists.append(win_dist)

    if return_multiplot and hist_pairs:
        from .plotting import plot_permutation_histogram_grid

        plot_permutation_histogram_grid(
            method_pairs=hist_pairs,
            win_distributions=hist_dists,
            observed_wins=hist_wins,
            p_values=hist_pvals,
            save_path=save_path,
            show=show_plot,
        )

    return pd.DataFrame(results)


def run_model_vs_model_tests(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    method_columns: Sequence[str],
    mse_column: Optional[str] = "mse",
    n_permutations: int = 10000,
    prefix1: str = "Model A",
    prefix2: str = "Model B",
    random_state: int | np.random.Generator | None = None,
    both_directions: bool = False,
) -> pd.DataFrame:
    """
    Compare matching methods between two models via one-tailed permutation tests.

    If `both_directions` is True, each output row includes directional statistics for
    both comparisons:
    - `{prefix1} > {prefix2}`
    - `{prefix2} > {prefix1}`
    """
    if len(df1) != len(df2):
        raise ValueError("DataFrames must be aligned and have the same row count.")

    missing_df1 = [col for col in method_columns if col not in df1.columns]
    missing_df2 = [col for col in method_columns if col not in df2.columns]
    if missing_df1 or missing_df2:
        raise KeyError(
            f"Missing columns - df1: {missing_df1 or 'none'}, df2: {missing_df2 or 'none'}"
        )

    rng = _as_rng(random_state)
    results: list[dict[str, object]] = []

    for method in method_columns:
        A = df1[method].to_numpy()
        B = df2[method].to_numpy()

        obs_wins_ab, _, p_value_ab, _ = bootstrap_permutation_test(
            A, B, n_permutations=n_permutations, random_state=rng
        )

        if both_directions:
            obs_wins_ba, _, p_value_ba, _ = bootstrap_permutation_test(
                B, A, n_permutations=n_permutations, random_state=rng
            )
            results.append(
                {
                    "Extraction Method": method,
                    f"Mean {prefix1}": float(np.mean(A)),
                    f"Mean {prefix2}": float(np.mean(B)),
                    f"Observed Wins ({prefix1} > {prefix2})": obs_wins_ab,
                    f"P-Value ({prefix1} > {prefix2})": p_value_ab,
                    f"Observed Wins ({prefix2} > {prefix1})": obs_wins_ba,
                    f"P-Value ({prefix2} > {prefix1})": p_value_ba,
                }
            )
        else:
            results.append(
                {
                    "Extraction Method": method,
                    f"Mean {prefix1}": float(np.mean(A)),
                    f"Mean {prefix2}": float(np.mean(B)),
                    "Observed Wins": obs_wins_ab,
                    "P-Value (A > B)": p_value_ab,
                }
            )

    if (
        mse_column
        and mse_column in df1.columns
        and mse_column in df2.columns
    ):
        if both_directions:
            results.append(
                {
                    "Extraction Method": "MSE",
                    f"Mean {prefix1}": float(df1[mse_column].mean()),
                    f"Mean {prefix2}": float(df2[mse_column].mean()),
                    f"Observed Wins ({prefix1} > {prefix2})": "-",
                    f"P-Value ({prefix1} > {prefix2})": "-",
                    f"Observed Wins ({prefix2} > {prefix1})": "-",
                    f"P-Value ({prefix2} > {prefix1})": "-",
                }
            )
        else:
            results.append(
                {
                    "Extraction Method": "MSE",
                    f"Mean {prefix1}": float(df1[mse_column].mean()),
                    f"Mean {prefix2}": float(df2[mse_column].mean()),
                    "Observed Wins": "-",
                    "P-Value (A > B)": "-",
                }
            )

    return pd.DataFrame(results)
