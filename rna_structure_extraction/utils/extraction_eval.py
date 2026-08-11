"""Utilities for evaluating secondary-structure extraction algorithms.

This module provides a flexible interface to benchmark multiple extraction
methods against model predictions.  Callers supply a list of extraction
callables (e.g., Nussinov, RiNALMo, graph matching, SPOT-RNA) and an optional
preprocessing function to convert raw model outputs (energies, logits, etc.)
into symmetric probability/weight matrices.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd

try:
    from joblib import Parallel, delayed
except ModuleNotFoundError:
    Parallel = None
    delayed = None

from ..extraction_algorithms.types import ExtractionMethod
from ..utils.types import PredictionRecord
from .ss_metrics import ss_f1


def _format_verbose_result(
    result: dict[str, float | str], methods: Sequence[ExtractionMethod]
) -> str:
    scores = ", ".join(
        f"{m.name}: {result[f'{m.name}_f1']:.3f}"
        for m in methods
        if not np.isnan(result[f"{m.name}_f1"])
    )
    return f"{result['filename']} — {scores}, MSE: {result['mse']:.4f}"


def _symmetrize_numpy(mat: np.ndarray) -> np.ndarray:
    a = np.asarray(mat, dtype=np.float32)
    upper = np.triu(a)
    return upper + np.triu(a, k=1).T


def evaluate_single_sequence(
    pred_record: PredictionRecord,
    methods: Sequence[ExtractionMethod],
    verbose: bool = False,
):
    """Evaluate a set of extraction methods for one sequence/prediction pair.

    Args:
        pred_record: PredictionRecord containing name/seq/pred/target (and optional processed_matrix).
        methods: List of :class:`ExtractionMethod` to run.
        verbose: If True, print per-method F1 scores.

    Returns:
        Dict with keys ``filename``, ``mse``, and per-method ``<name>_f1`` and
        ``<name>_time`` entries.
    """

    name = pred_record.name
    seq = pred_record.seq

    L = len(seq)
    pred_raw = np.asarray(pred_record.pred_matrix[:L, :L])
    true = np.asarray(pred_record.target_adj[:L, :L])

    sym_true = _symmetrize_numpy(true)

    # Prefer post-processed matrix if provided; else use raw
    base_pred = (
        pred_record.processed_matrix[:L, :L]
        if pred_record.processed_matrix is not None
        else pred_raw
    )
    sym_pred = _symmetrize_numpy(base_pred)

    mse = float(np.mean((np.triu(sym_pred, k=1) - np.triu(sym_true, k=1)) ** 2))

    results = {"filename": name, "mse": mse}

    for method in methods:
        t0 = time.perf_counter()
        try:
            adj = method.fn(sym_pred, seq, **(method.kwargs or {}))
            f1 = float(ss_f1(sym_true, adj))
            duration = float(time.perf_counter() - t0)
        except Exception:
            # Keep evaluation running even if a method fails
            f1 = np.nan
            duration = np.nan

        results[f"{method.name}_f1"] = f1
        results[f"{method.name}_time"] = duration

    if verbose:
        print(_format_verbose_result(results, methods), flush=True)

    return results


def evaluate_extractions(
    predictions: Iterable[PredictionRecord],
    methods: Sequence[ExtractionMethod],
    n_jobs: int = -1,
    backend: str = "loky",
    verbose: bool = False,
) -> pd.DataFrame:
    """Parallel evaluation of multiple extraction algorithms.

    Args:
        predictions: Iterable of PredictionRecord (name, seq, pred, target).
        methods: List of extraction methods to run.
        n_jobs: Number of workers for Joblib (``-1`` uses all cores).
        backend: Joblib backend (``"loky"`` for multiprocessing, ``"threading"`` for threads).
        verbose: If True, print per-sequence method scores.

    Returns:
        DataFrame containing ``filename``, ``mse``, and per-method F1/time columns.
    """

    predictions = list(predictions)

    if n_jobs == -1:
        n_jobs = os.cpu_count() or 1

    if n_jobs == 1:
        results = []
        total = len(predictions)
        for idx, pred in enumerate(predictions, start=1):
            result = evaluate_single_sequence(pred, methods, verbose=False)
            results.append(result)
            if verbose:
                print(f"[{idx}/{total}] {_format_verbose_result(result, methods)}", flush=True)
    elif backend == "threading":
        results = [None] * len(predictions)
        total = len(predictions)
        with ThreadPoolExecutor(max_workers=n_jobs) as executor:
            future_to_idx = {
                executor.submit(evaluate_single_sequence, pred, methods, False): idx
                for idx, pred in enumerate(predictions)
            }
            completed = 0
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                result = future.result()
                results[idx] = result
                completed += 1
                if verbose:
                    print(
                        f"[{completed}/{total}] {_format_verbose_result(result, methods)}",
                        flush=True,
                    )
    elif Parallel is None or delayed is None:
        results = []
        total = len(predictions)
        for idx, pred in enumerate(predictions, start=1):
            result = evaluate_single_sequence(pred, methods, verbose=False)
            results.append(result)
            if verbose:
                print(f"[{idx}/{total}] {_format_verbose_result(result, methods)}", flush=True)
    else:
        worker = delayed(evaluate_single_sequence)
        results = Parallel(n_jobs=n_jobs, backend=backend)(
            worker(pred, methods, verbose) for pred in predictions
        )

    # Ensure deterministic column order: filename, mse, then grouped method metrics
    columns: List[str] = ["filename", "mse"]
    for m in methods:
        columns.extend([f"{m.name}_f1", f"{m.name}_time"])

    return pd.DataFrame(results)[columns]
