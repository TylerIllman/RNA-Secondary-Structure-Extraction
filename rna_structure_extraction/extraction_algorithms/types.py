"""Shared typing for extraction algorithms.

An extraction algorithm is any callable that takes a symmetric weight/probability
matrix and an RNA sequence string, and returns a symmetric adjacency matrix of
the same shape indicating predicted base pairs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Protocol

import numpy as np


class ExtractionAlgorithm(Protocol):
    def __call__(self, weights: np.ndarray, seq: str, **kwargs) -> np.ndarray: ...


@dataclass
class ExtractionMethod:
    """Lightweight wrapper carrying a name + callable + default kwargs."""

    name: str
    fn: ExtractionAlgorithm
    kwargs: Mapping | None = field(default_factory=dict)

    def __call__(self, weights: np.ndarray, seq: str, **override_kwargs) -> np.ndarray:
        merged = {**(self.kwargs or {}), **override_kwargs}
        return self.fn(weights, seq, **merged)


__all__ = ["ExtractionAlgorithm", "ExtractionMethod"]
