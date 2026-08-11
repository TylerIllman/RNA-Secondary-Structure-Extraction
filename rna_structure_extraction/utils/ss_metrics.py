"""Secondary-structure metrics utilities.

Metric logic in this file is adapted from RiNALMo secondary-structure code.
"""

import numpy as np

try:
    from sklearn.metrics import precision_score, recall_score
except ModuleNotFoundError:
    def precision_score(y_true, y_pred, zero_division=0.0):
        y_true = np.asarray(y_true).astype(bool)
        y_pred = np.asarray(y_pred).astype(bool)
        tp = np.sum(y_true & y_pred)
        predicted_positive = np.sum(y_pred)
        if predicted_positive == 0:
            return float(zero_division)
        return float(tp / predicted_positive)


    def recall_score(y_true, y_pred, zero_division=0.0):
        y_true = np.asarray(y_true).astype(bool)
        y_pred = np.asarray(y_pred).astype(bool)
        tp = np.sum(y_true & y_pred)
        actual_positive = np.sum(y_true)
        if actual_positive == 0:
            return float(zero_division)
        return float(tp / actual_positive)

EPSILON = 1e-5


def _relax_ss(ss_mat: np.ndarray) -> np.ndarray:
    """Relax pair adjacency by allowing one-step neighborhood offsets."""
    ss_mat = np.pad(ss_mat, ((1, 1), (1, 1)), mode="constant")

    relax_pairs = (
        np.roll(ss_mat, shift=1, axis=-1)
        + np.roll(ss_mat, shift=-1, axis=-1)
        + np.roll(ss_mat, shift=1, axis=-2)
        + np.roll(ss_mat, shift=-1, axis=-2)
    )

    relaxed_ss = ss_mat + relax_pairs
    relaxed_ss = relaxed_ss[..., 1:-1, 1:-1]
    return np.clip(relaxed_ss, 0, 1)


def ss_recall(
    target_ss: np.ndarray, pred_ss: np.ndarray, allow_flexible_pairings: bool = True
) -> float:
    """Compute upper-triangle recall for predicted base pairs."""
    if allow_flexible_pairings:
        pred_ss = _relax_ss(pred_ss)

    seq_len = target_ss.shape[-1]
    upper_tri_idcs = np.triu_indices(seq_len, k=1)

    return recall_score(
        target_ss[upper_tri_idcs], pred_ss[upper_tri_idcs], zero_division=0.0
    )


def ss_precision(
    target_ss: np.ndarray, pred_ss: np.ndarray, allow_flexible_pairings: bool = True
) -> float:
    """Compute upper-triangle precision for predicted base pairs."""
    if allow_flexible_pairings:
        target_ss = _relax_ss(target_ss)

    seq_len = target_ss.shape[-1]
    upper_tri_idcs = np.triu_indices(seq_len, k=1)

    return precision_score(
        target_ss[upper_tri_idcs], pred_ss[upper_tri_idcs], zero_division=0.0
    )


def ss_f1(
    target_ss: np.ndarray, pred_ss: np.ndarray, allow_flexible_pairings: bool = True
) -> float:
    """Compute F1 score from ss_precision and ss_recall."""
    precision = ss_precision(
        target_ss, pred_ss, allow_flexible_pairings=allow_flexible_pairings
    )
    recall = ss_recall(
        target_ss, pred_ss, allow_flexible_pairings=allow_flexible_pairings
    )

    if precision + recall < EPSILON:
        return 0.0

    return (2 * precision * recall) / (precision + recall)


__all__ = ["ss_f1", "ss_precision", "ss_recall"]
