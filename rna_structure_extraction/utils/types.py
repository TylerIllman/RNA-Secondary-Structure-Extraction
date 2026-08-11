"""Shared data records for sequence IO, predictions, and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, TypedDict

try:
    from typing import NotRequired
except ImportError:
    try:
        from typing_extensions import NotRequired
    except ImportError:
        class NotRequired:
            """Runtime-only fallback for older Python versions."""

            def __class_getitem__(cls, item):
                return item

import numpy as np


@dataclass
class SequenceRecord:
    """Ground-truth sequence record with optional encodings."""

    name: str
    seq: str
    one_hot: np.ndarray
    target_adj: np.ndarray
    seq_int: Optional[np.ndarray] = None


@dataclass
class PredictionRecord:
    """Model prediction aligned with its ground truth."""

    name: str
    seq: str
    target_adj: np.ndarray
    pred_matrix: np.ndarray
    processed_matrix: Optional[np.ndarray] = None
    seq_int: Optional[np.ndarray] = None
    one_hot: Optional[np.ndarray] = None


@dataclass
class StructurePredictionOutput:
    """Standardized structure prediction output from model wrappers."""

    raw_model_output: np.ndarray
    processed_model_output: Optional[np.ndarray] = None


__all__ = ["SequenceRecord", "PredictionRecord", "StructurePredictionOutput"]


class TrainBatch(TypedDict):
    """Training/eval batch with canonical key names."""

    x: np.ndarray
    y: np.ndarray
    seq_int: NotRequired[np.ndarray]


class PredBatch(TypedDict, total=False):
    """Prediction batch (x required, seq_int optional depending on model)."""

    x: np.ndarray
    seq_int: np.ndarray


__all__ += ["TrainBatch", "PredBatch"]
