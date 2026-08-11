"""
Data loading and preprocessing utilities.

Functions for loading RNA secondary structure data from CT files and
preparing it for model training and evaluation.
"""

from __future__ import annotations

import os
from typing import List, Union

import numpy as np

try:
    import jax.numpy as jnp
except ModuleNotFoundError:
    jnp = np

from .types import SequenceRecord


def pad_structure_matrix(
    struct: List[List[Union[int, float]]], seq_len: int, max_n: int
):
    """
    Pads a square structure matrix to shape (max_n, max_n).

    Args:
        struct: RNA structure matrix of shape (seq_len, seq_len)
        seq_len: Length of the original RNA sequence
        max_n: Desired final padded size

    Returns:
        Padded structure matrix of shape (max_n, max_n)
    """
    padded = np.zeros((max_n, max_n))
    padded[:seq_len, :seq_len] = struct
    return padded


def load_ct_file(ct_file: str):
    """
    Loads an RNA sequence and its secondary structure from a .ct file.

    Args:
        ct_file: Path to a .ct file

    Returns:
        tuple: (sequence, structure)
            - sequence (str): RNA sequence as a string
            - structure (np.ndarray): Adjacency matrix (n, n)
    """
    with open(ct_file, "r") as f:
        lines = f.readlines()

    if not lines:
        print(f"Warning: Empty CT file skipped: {ct_file}")
        return None, None

    header = lines[0].strip()
    if not header:
        print(f"Warning: Malformed CT header skipped: {ct_file}")
        return None, None

    header_tokens = header.split()
    if not header_tokens:
        print(f"Warning: Malformed CT header skipped: {ct_file}")
        return None, None

    try:
        n = int(header_tokens[0])
    except ValueError:
        print(f"Warning: Non-integer CT length skipped: {ct_file}")
        return None, None

    if n <= 0 or len(lines) < n + 1:
        print(f"Warning: Truncated or invalid CT file skipped: {ct_file}")
        return None, None

    structure = np.zeros((n, n))
    sequence_tokens: list[str] = []

    for line in lines[1 : n + 1]:
        splitLine = line.split()
        if len(splitLine) < 5:
            print(f"Warning: Malformed CT row skipped file: {ct_file}")
            return None, None
        sequence_tokens.append(splitLine[1])
        try:
            i = int(splitLine[0])
            j = int(splitLine[4])
        except ValueError:
            print(f"Warning: Non-integer CT row skipped file: {ct_file}")
            return None, None
        if i <= 0 or i > n or j > n:
            print(f"Warning: Out-of-range CT index skipped file: {ct_file}")
            return None, None
        if j > 0:
            structure[i - 1, j - 1] = 1

    sequence = "".join(sequence_tokens)
    return sequence, structure


def load_all_ct_files(
    directory: str,
    MAX_N: int,
    return_records: bool = False,
    preprocess_targets: bool = False,
):
    """
    Loads all CT files from a directory.

    Args:
        directory: Path to directory containing .ct files
        MAX_N: Maximum sequence length
        return_records: If True, return SequenceRecord list instead of raw tuples.
        preprocess_targets: If True, run preprocess_all_structures on targets (when returning records).

    Returns:
        - If return_records is False: (sequences, structures, names)
        - If return_records is True:  List[SequenceRecord]
    """
    seqs, structures, names = [], [], []
    ct_files = [f for f in os.listdir(directory) if f.endswith(".ct")]

    for ct_file in ct_files:
        filepath = os.path.join(directory, ct_file)
        seq, struct = load_ct_file(filepath)

        if seq is None:
            continue

        if len(seq) > MAX_N:
            print(f"Warning: Skipping {ct_file}: length {len(seq)} > MAX_N={MAX_N}")
            continue

        seqs.append(seq)
        structures.append(struct)
        names.append(ct_file)

    targets = (
        preprocess_all_structures(structures, MAX_N)
        if preprocess_targets
        else structures
    )

    records = load_sequence_records_from_ct(seqs, targets, names, MAX_N)

    if return_records:
        return records

    return seqs, targets, names


def preprocess_target_struc_energy(target_mat, MAX_N):
    """
    Processes a target structure matrix for energy-based loss.

    - Adds 1 to diagonal for unpaired bases (no 1s in their row)
    - Leaves diagonal as 0 for paired bases
    - Masks to upper triangle
    - Pads to (MAX_N, MAX_N)

    Args:
        target_mat: Binary structure matrix of shape (n, n)
        MAX_N: Maximum sequence length for padding

    Returns:
        Padded upper-triangular processed matrix (MAX_N, MAX_N)
    """
    target_arr = np.array(target_mat, copy=True)
    n = target_arr.shape[0]
    row_has_pair = np.sum(target_arr, axis=1) >= 1
    diag_values = (~row_has_pair).astype(target_arr.dtype)
    np.fill_diagonal(target_arr, diag_values)

    update_mat = np.triu(target_arr)

    pad_amount = ((0, MAX_N - n), (0, MAX_N - n))
    return jnp.pad(update_mat, pad_amount, constant_values=0)


def preprocess_all_structures(structs: List[List[List[Union[int, float]]]], MAX_N: int):
    """
    Preprocesses all structures for training.

    Args:
        structs: List of structure matrices
        MAX_N: Maximum sequence length

    Returns:
        List of preprocessed structure matrices
    """
    return [preprocess_target_struc_energy(s, MAX_N) for s in structs]


def load_sequence_records_from_ct(
    seqs: list[str], targets: list[np.ndarray], names: list[str], MAX_N: int
) -> list[SequenceRecord]:
    """Construct SequenceRecord objects from raw sequences/targets."""
    from .encode_decode import one_hot_encode, seq_to_int_arr

    records: list[SequenceRecord] = []
    for name, seq, tgt in zip(names, seqs, targets):
        records.append(
            SequenceRecord(
                name=name,
                seq=seq,
                one_hot=np.array(one_hot_encode(seq, MAX_N), dtype=np.float32),
                target_adj=np.array(tgt, dtype=np.float32),
                seq_int=np.array(seq_to_int_arr(seq, MAX_N), dtype=np.int32),
            )
        )
    return records


def load_archiveii_rinalmo_prediction_records(
    *args, **kwargs
):
    """
    Backwards-compatible wrapper for the dedicated RiNALMo testing utilities.
    """
    from .rinalmo_testing import (
        load_archiveii_rinalmo_prediction_records as _load_archiveii_rinalmo_prediction_records,
    )

    return _load_archiveii_rinalmo_prediction_records(*args, **kwargs)


def prepare_training_target_structures(seq_dir, MAX_N, batch_size: int = 16):
    """
    Complete data preparation pipeline for training.

    Args:
        seq_dir: Directory containing CT files
        MAX_N: Maximum sequence length
        batch_size: Size of batches to be returned

    Returns:
        dict with:
            - sequence_records: list of SequenceRecord
            - batches: list of TrainBatch dicts ready for training
    """

    records = load_all_ct_files(
        seq_dir, MAX_N, return_records=True, preprocess_targets=True
    )
    batches = list(make_batches_from_records(records, batch_size=batch_size))

    return {"sequence_records": records, "batches": batches}


def model_weight_file_name(model_name: str, features: list[int], MAX_N: int):
    """
    Generate standardized model weight filename.

    Args:
        model_name: Name of the model
        features: List of hidden layer sizes
        MAX_N: Maximum sequence length

    Returns:
        Standardized filename string
    """
    from datetime import datetime

    timestamp = datetime.now().strftime("%d%m-%H%M")
    features_str = "-".join(map(str, features))
    return f"{model_name}_{MAX_N}n_{features_str}_{timestamp}"


def symmetrize(mat):
    """
    Symmetrize a matrix using upper triangle.

    Args:
        mat: Square matrix (N, N)

    Returns:
        Symmetric matrix where result[i,j] = result[j,i]
    """
    upper = jnp.triu(mat)
    return upper + jnp.triu(mat, k=1).T


def trim_bottom_right(mat, m):
    """
    Return the top-left m×m submatrix of an n×n matrix (trims right + bottom).
    """
    a = np.asarray(mat)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"Expected a square 2D matrix, got shape {a.shape}")
    n = a.shape[0]
    if not (0 <= m <= n):
        raise ValueError(f"m must be between 0 and {n}, got {m}")
    return a[:m, :m]


def make_batches_from_records(records: List[SequenceRecord], batch_size: int):
    """Build batches from SequenceRecord objects."""
    for i in range(0, len(records), batch_size):
        chunk = records[i : i + batch_size]
        yield {
            "x": jnp.stack([rec.one_hot for rec in chunk]).astype(jnp.float32),
            "y": jnp.stack([rec.target_adj for rec in chunk]).astype(jnp.float32),
            "seq_int": (
                jnp.stack([rec.seq_int for rec in chunk]).astype(jnp.int32)
                if chunk[0].seq_int is not None
                else None
            ),
        }


def make_batches_from_arrays(
    inputs: List[np.ndarray],
    targets: List[np.ndarray],
    seq_int_arrs: List[np.ndarray],
    batch_size: int,
):
    """Build batches from raw input/target/sequence-int arrays."""
    for i in range(0, len(inputs), batch_size):
        yield {
            "x": jnp.stack(inputs[i : i + batch_size]).astype(jnp.float32),
            "y": jnp.stack(targets[i : i + batch_size]).astype(jnp.float32),
            "seq_int": jnp.stack(seq_int_arrs[i : i + batch_size]).astype(jnp.int32),
        }
