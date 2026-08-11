"""
Sequence encoding and decoding utilities.

Functions for converting RNA sequences to numerical representations
(one-hot encoding, integer encoding, etc.)
"""

import jax.numpy as jnp
import numpy as np

from .constants import base_to_index


def one_hot_encode(sequence: str, max_n: int):
    """
    Converts an RNA sequence string into a one-hot encoded array and pads to `max_n`.

    Args:
        sequence: RNA sequence (e.g., "AUGCU")
        max_n: Desired total sequence length after padding

    Returns:
        Array of shape (max_n, 4) with one-hot encoding
    """
    base_to_onehot = {
        "A": [1, 0, 0, 0],
        "C": [0, 1, 0, 0],
        "G": [0, 0, 1, 0],
        "U": [0, 0, 0, 1],
    }
    onehot = [base_to_onehot[b] for b in sequence]
    pad_len = max_n - len(sequence)
    padding = [[0, 0, 0, 0]] * pad_len
    return np.array(onehot + padding)


def seq_to_int_arr(seq, max_n):
    """
    Converts RNA sequence to integer array (for Nussinov model).

    Args:
        seq: RNA sequence string
        max_n: Maximum sequence length

    Returns:
        Integer-encoded sequence with padding (0 = PAD)
    """
    char_map = base_to_index
    int_encoded_seq = [char_map[b] for b in seq]
    pad_len = max_n - len(seq)
    padding = [0] * pad_len  # PAD = 0
    return jnp.array(int_encoded_seq + padding)


def pairs_to_adj_mat(pairs, N):
    """
    Converts a list of base pairs into a symmetric adjacency matrix.

    Args:
        pairs: List of base pairs (i, j)
        N: Length of the RNA sequence

    Returns:
        Binary adjacency matrix of shape (N, N)
    """
    adj = np.zeros((N, N), dtype=int)
    for i, j in pairs:
        adj[i][j] = 1
        adj[j][i] = 1  # Symmetric
    return adj
